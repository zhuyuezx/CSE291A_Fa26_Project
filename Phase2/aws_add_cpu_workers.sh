#!/usr/bin/env bash
# Run from the project account's authenticated AWS CloudShell.
set -euo pipefail
export AWS_PAGER=""

region=us-west-2
expected_account=212757224153
seed=i-067f22e42d8005c0d
batch=fengfei-cpu-pilot-20261122
types=(c8g.xlarge m8i.large)
architectures=(arm64 amd64)
names=(fengfei-cpu-c3-arm fengfei-cpu-c4-intel)

if [[ $# -gt 1 || ( $# -eq 1 && $1 != --apply ) ]]; then
  echo 'Usage: bash aws_add_cpu_workers.sh [--apply]' >&2
  exit 2
fi

aws_region() {
  aws --region "$region" "$@"
}

account=$(aws_region sts get-caller-identity --query Account --output text)
if [[ "$account" != "$expected_account" ]]; then
  echo 'The authenticated account does not match the project account.' >&2
  exit 1
fi

inventory=$(aws_region ec2 describe-instances --output json)
worker=$(jq -cer --arg id "$seed" \
  '.Reservations[].Instances[] | select(.InstanceId == $id and .State.Name == "running")' <<< "$inventory")
subnet=$(jq -er '.SubnetId | select(length > 0)' <<< "$worker")
zone=$(jq -er '.Placement.AvailabilityZone | select(length > 0)' <<< "$worker")
key_name=$(jq -er '.KeyName | select(length > 0)' <<< "$worker")
groups=$(jq -ce '[.SecurityGroups[].GroupId] | select(length > 0)' <<< "$worker")
network=$(jq -cn --arg subnet "$subnet" --argjson groups "$groups" \
  '[{DeviceIndex:0,SubnetId:$subnet,Groups:$groups,AssociatePublicIpAddress:true,DeleteOnTermination:true}]')

existing=$(jq -c --arg batch "$batch" \
  '[.Reservations[].Instances[] | select(.State.Name != "terminated" and .State.Name != "shutting-down")
    | select(any(.Tags[]?; .Key == "Allocation" and .Value == $batch))]' <<< "$inventory")
unset ids images disks
declare -a ids images disks
planned=()
for i in "${!types[@]}"; do
  ids[$i]=$(jq -r --arg type "${types[$i]}" \
    '.[] | select(.InstanceType == $type) | .InstanceId' <<< "$existing")
  if [[ -z ${ids[$i]} ]]; then
    planned+=("${types[$i]}")
  elif [[ ! ${ids[$i]} =~ ^i-[0-9a-f]+$ ]]; then
    echo "Multiple existing instances found for ${types[$i]}; inspect the Allocation tag." >&2
    exit 1
  fi
done

if (( ${#planned[@]} )); then
  quota=$(aws_region service-quotas get-service-quota --service-code ec2 \
    --quota-code L-1216C47A --query 'Quota.Value' --output text)
  active_types=$(jq -c '[.Reservations[].Instances[]
    | select(.State.Name | IN("pending", "running", "stopping"))
    | select(.InstanceLifecycle == null and .Placement.Tenancy != "host")
    | .InstanceType | select(test("^[acdhimrtz]") and (startswith("hpc") | not))]' <<< "$inventory")
  mapfile -t lookup_types < <(jq -nr --argjson active "$active_types" \
    --args '$active + $ARGS.positional | unique[]' "${planned[@]}")
  details=$(aws_region ec2 describe-instance-types --instance-types "${lookup_types[@]}" --output json)
  planned_json=$(jq -nc --args '$ARGS.positional' "${planned[@]}")
  counts=$(jq -er --argjson active "$active_types" --argjson planned "$planned_json" --argjson quota "$quota" '
    (.InstanceTypes | map({key:.InstanceType, value:.VCpuInfo.DefaultVCpus}) | from_entries) as $vcpu
    | def cores($types): [$types[] | $vcpu[.] // error("Missing vCPU count")] | add // 0;
    cores($active) as $used | cores($planned) as $new
    | "\($used) used + \($new) new / \($quota) Standard vCPUs",
      (if $used + $new <= $quota then "fits" else "over quota" end)' <<< "$details")
  printf '%s\n' "$counts"
  [[ $counts == *$'\nfits' ]] || exit 1
fi

shutdown_script=$(cat <<'SHUTDOWN'
#!/bin/bash
set -eu
systemd-run --unit=cse291-pilot-stop --on-active=3h /usr/sbin/poweroff
SHUTDOWN
)

launch() {
  local i=$1
  shift
  aws_region ec2 run-instances "$@" --count 1 --instance-type "${types[$i]}" \
    --image-id "${images[$i]}" --key-name "$key_name" --network-interfaces "$network" \
    --block-device-mappings "${disks[$i]}" --instance-initiated-shutdown-behavior stop \
    --metadata-options 'HttpTokens=required,HttpEndpoint=enabled' --user-data "$shutdown_script" \
    --client-token "$batch-${types[$i]}" \
    --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=${names[$i]}},{Key=Allocation,Value=$batch}]" \
    "ResourceType=volume,Tags=[{Key=Allocation,Value=$batch}]" \
    --query 'Instances[0].InstanceId' --output text
}

# Qualify every missing instance before submitting either actual launch.
for i in "${!types[@]}"; do
  [[ -z ${ids[$i]} ]] || continue
  offered=$(aws_region ec2 describe-instance-type-offerings --location-type availability-zone \
    --filters "Name=location,Values=$zone" "Name=instance-type,Values=${types[$i]}" \
    --query 'length(InstanceTypeOfferings)' --output text)
  [[ "$offered" == 1 ]] || { echo "${types[$i]} is not offered in $zone." >&2; exit 1; }
  image=$(aws_region ec2 describe-images --owners 099720109477 \
    --filters "Name=name,Values=ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-${architectures[$i]}-server-*" \
    'Name=state,Values=available' --query 'sort_by(Images,&CreationDate)[-1]' --output json)
  images[$i]=$(jq -er '.ImageId | select(type == "string" and startswith("ami-"))' <<< "$image") || {
    echo "No available Canonical Ubuntu 24.04 AMI for ${architectures[$i]} in $region." >&2
    exit 1
  }
  disks[$i]=$(jq -ce '
    .RootDeviceName as $root | select($root != null and .State == "available")
    | ([.BlockDeviceMappings[] | select(.DeviceName == $root) | .Ebs.VolumeSize, 20] | max) as $size
    | [{DeviceName:$root,Ebs:{VolumeSize:$size,VolumeType:"gp3",DeleteOnTermination:true,Encrypted:true}}]' <<< "$image")
  dry_run=$(launch "$i" --dry-run 2>&1) || true
  [[ $dry_run == *DryRunOperation* ]] || { printf '%s\n' "$dry_run" >&2; exit 1; }
  printf '%s %s in %s passed DryRun\n' "${names[$i]}" "${types[$i]}" "$zone"
done

if [[ ${1:-} != --apply ]]; then
  echo 'Preflight complete. Supply --apply to launch.'
  exit 0
fi

for i in "${!types[@]}"; do
  if [[ -z ${ids[$i]} ]]; then
    ids[$i]=$(launch "$i")
  fi
  printf '%s %s\n' "${names[$i]}" "${ids[$i]}"
done
aws_region ec2 wait instance-running --instance-ids "${ids[@]}"
aws_region ec2 describe-instances --instance-ids "${ids[@]}" \
  --query 'Reservations[].Instances[].[Tags[?Key==`Name`]|[0].Value,InstanceId,InstanceType,State.Name,Placement.AvailabilityZone,PrivateIpAddress,PublicIpAddress]' \
  --output table
