#!/usr/bin/env bash
# CloudShell launcher for the two-worker pilot. The script owns the resources it creates.
set -euo pipefail
export AWS_PAGER="" AWS_MAX_ATTEMPTS=3
umask 077
region=us-west-2
zone=us-west-2a
bundle=$(realpath "${1:?Usage: bash Phase2/aws_pilot.sh /path/to/pilot-kit.tar.gz}")
[[ -f $bundle ]]
for command in aws curl ssh ssh-keygen scp tar timeout; do command -v "$command" >/dev/null; done
tar -tzf "$bundle" Phase2/aws_pilot_node.sh Phase2/start_endpoint.sh >/dev/null
work=$(mktemp -d "${CSE291A_PILOT_DIR:-$HOME}/cse291a-pilot.XXXXXXXX")
label="cse291a-${work##*.}"
declare -A instance=() private=() public=()
router_group= worker_group= key_ready= launch_started=

ec2() { aws ec2 "$1" --region "$region" "${@:2}"; }

collect() {
  local host
  for host in router arm x86; do
    [[ -n ${instance[$host]:-} ]] || continue
    timeout 35s scp -q -F "$work/ssh.conf" -r "pilot-$host:cse291a-pilot/results" "$work/$host" || true
  done
}

cleanup() {
  local code=$? discovered group host id cleaned=true
  local -a ids=("${instance[@]}")
  local -a outputs=(logs)
  trap - EXIT INT TERM
  set +e
  if [[ -f $work/ssh.conf ]]; then collect; fi
  if [[ -n $launch_started ]]; then
    # Recover a launch accepted by AWS even if its CLI request timed out.
    if discovered=$(ec2 describe-instances --filters "Name=tag:CSE291APilot,Values=$label" \
      'Name=instance-state-name,Values=pending,running,stopping,stopped,shutting-down' \
      --query 'Reservations[].Instances[].InstanceId' --output text); then
      while read -r id; do [[ $id == i-* ]] && ids+=("$id"); done < <(tr '\t ' '\n' <<<"$discovered")
    else
      cleaned=false
    fi
  fi
  if ((${#ids[@]})); then
    mapfile -t ids < <(printf '%s\n' "${ids[@]}" | sort -u)
    echo "Terminating own pilot instances: ${ids[*]}"
    ec2 terminate-instances --instance-ids "${ids[@]}" >"$work/logs/terminate.json" && \
      timeout 180s aws ec2 wait instance-terminated --region "$region" --instance-ids "${ids[@]}" || cleaned=false
  fi
  for group in "$worker_group" "$router_group"; do
    if [[ -n $group ]]; then ec2 delete-security-group --group-id "$group" || cleaned=false; fi
  done
  if [[ -n $key_ready ]]; then ec2 delete-key-pair --key-name "$label" || cleaned=false; fi
  if [[ $cleaned == true ]]; then rm -f -- "$work/pilot-key" "$work/pilot-key.pub"; fi
  for host in router arm x86; do if [[ -d $work/$host ]]; then outputs+=("$host"); fi; done
  if tar -czf "$work/results.tar.gz" -C "$work" "${outputs[@]}"; then
    echo "Download $work/results.tar.gz with CloudShell Actions > Download file."
  else
    echo "Archive creation failed. Logs and any collected files are in $work." >&2
    if ((code == 0)); then code=1; fi
  fi
  if [[ $cleaned != true ]]; then
    echo "Check EC2 in $region for tag CSE291APilot=$label and the resources listed in $work/ids." >&2
    if ((code == 0)); then code=1; fi
  fi
  exit "$code"
}

mkdir -p "$work/logs"
touch "$work/ids"
echo "Pilot tag $label. State and logs: $work"
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

read -r subnet vpc < <(ec2 describe-subnets \
  --filters "Name=availability-zone,Values=$zone" Name=default-for-az,Values=true Name=state,Values=available \
  --query 'Subnets[0].[SubnetId,VpcId]' --output text)
if [[ $subnet != subnet-* || $vpc != vpc-* ]]; then
  echo "No default subnet found in $zone. No instance was launched." >&2
  exit 1
fi
egress=$(curl -4fsS --connect-timeout 5 --max-time 10 https://checkip.amazonaws.com)
if [[ ! $egress =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]]; then echo "CloudShell IPv4 detection failed." >&2; exit 1; fi
ssh-keygen -q -t ed25519 -N '' -f "$work/pilot-key"
ec2 import-key-pair --key-name "$label" --public-key-material "fileb://$work/pilot-key.pub" >"$work/logs/key.json"
key_ready=yes
echo "key $label" >>"$work/ids"
for role in router worker; do
  group=$(ec2 create-security-group --vpc-id "$vpc" --group-name "$label-$role" \
    --description "Temporary CSE291A pilot $role" --query GroupId --output text)
  printf '%s-group %s\n' "$role" "$group" >>"$work/ids"
  if [[ $role == router ]]; then router_group=$group; else worker_group=$group; fi
done
ec2 authorize-security-group-ingress --group-id "$router_group" --protocol tcp --port 22 --cidr "$egress/32" >/dev/null
for port in 22 8081 8082; do
  ec2 authorize-security-group-ingress --group-id "$worker_group" --protocol tcp --port "$port" --source-group "$router_group" >/dev/null
done

cat >"$work/user-data.sh" <<'USER_DATA'
#!/bin/bash
shutdown -P +90 'CSE291A pilot lifetime elapsed'
USER_DATA

launch() {
  local role=$1 type=$2 arch=$3 group=$4 result
  local ami="resolve:ssm:/aws/service/canonical/ubuntu/server/noble/stable/current/$arch/hvm/ebs-gp3/ami-id"
  local -a options=(--subnet-id "$subnet" --security-group-ids "$group" --associate-public-ip-address
    --count 1 --image-id "$ami" --instance-type "$type" --key-name "$label"
    --instance-initiated-shutdown-behavior terminate --metadata-options HttpTokens=required
    --user-data "file://$work/user-data.sh" --client-token "$label-$role"
    --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$label-$role},{Key=CSE291APilot,Value=$label}]")
  if [[ ${5:-} == check ]]; then
    result=$(ec2 run-instances --dry-run "${options[@]}" 2>&1) || true
    if [[ $result != *DryRunOperation* ]]; then printf '%s: %s\n' "$role" "$result" >&2; return 1; fi
    return
  fi
  result=$(ec2 run-instances "${options[@]}" --query 'Instances[0].InstanceId' --output text)
  [[ $result =~ ^i-[a-f0-9]+$ ]]
  instance[$role]=$result
  printf '%s %s\n' "$role" "${instance[$role]}" >>"$work/ids"
}

launch router c7g.medium arm64 "$router_group" check
launch arm c7g.xlarge arm64 "$worker_group" check
launch x86 c7i.xlarge amd64 "$worker_group" check
launch_started=yes
launch router c7g.medium arm64 "$router_group"
launch arm c7g.xlarge arm64 "$worker_group"
launch x86 c7i.xlarge amd64 "$worker_group"
echo "Pilot instances submitted. Waiting for running state."
timeout 300s aws ec2 wait instance-running --region "$region" --instance-ids "${instance[@]}"

for role in router arm x86; do
  undeleted=$(ec2 describe-instances --instance-ids "${instance[$role]}" \
    --query 'Reservations[].Instances[].BlockDeviceMappings[] | [?Ebs.DeleteOnTermination==`false`].[DeviceName,Ebs.VolumeId]' \
    --output text)
  while read -r device volume; do
    if [[ $volume == vol-* ]]; then
      echo "volume $volume" >>"$work/ids"
      ec2 modify-instance-attribute --instance-id "${instance[$role]}" \
        --block-device-mappings "DeviceName=$device,Ebs={DeleteOnTermination=true}"
    fi
  done <<<"$undeleted"
  read -r "private[$role]" "public[$role]" < <(ec2 describe-instances --instance-ids "${instance[$role]}" \
    --query 'Reservations[0].Instances[0].[PrivateIpAddress,PublicIpAddress]' --output text)
done
if [[ ${public[router]} == None || ${private[arm]} == None || ${private[x86]} == None ]]; then
  echo 'The pilot instances did not receive the required IP addresses.' >&2
  exit 1
fi
cat >"$work/ssh.conf" <<SSH_CONFIG
Host pilot-router
  HostName ${public[router]}
Host pilot-arm
  HostName ${private[arm]}
  ProxyJump pilot-router
Host pilot-x86
  HostName ${private[x86]}
  ProxyJump pilot-router
Host *
  User ubuntu
  IdentityFile $work/pilot-key
  UserKnownHostsFile $work/known_hosts
  IdentitiesOnly yes
  StrictHostKeyChecking accept-new
  BatchMode yes
  ConnectTimeout 8
  ServerAliveInterval 15
SSH_CONFIG

setup() {
  local role=$1 host="pilot-$1" mode=worker
  if [[ $role == router ]]; then mode=router; fi
  timeout 175s bash -c 'until ssh -q -F "$1" "$2" true; do sleep 3; done' _ "$work/ssh.conf" "$host"
  scp -q -F "$work/ssh.conf" "$bundle" "$host:cse291a-pilot.tar.gz"
  ssh -F "$work/ssh.conf" "$host" 'mkdir -p cse291a-pilot && tar -xzf cse291a-pilot.tar.gz -C cse291a-pilot'
  timeout 12m ssh -F "$work/ssh.conf" "$host" \
    bash cse291a-pilot/Phase2/aws_pilot_node.sh "$mode" "${private[$role]}"
}

echo 'Installing the Ubuntu dependencies and downloading the pinned model on the workers.'
setup router >"$work/logs/router-setup.log" 2>&1
setup arm >"$work/logs/arm-setup.log" 2>&1 & arm_setup=$!
setup x86 >"$work/logs/x86-setup.log" 2>&1 & x86_setup=$!
setup_ok=true
wait "$arm_setup" || setup_ok=false
wait "$x86_setup" || setup_ok=false
if [[ $setup_ok != true ]]; then echo "Worker setup failed. See $work/logs." >&2; exit 1; fi
echo "Both workers are reachable. Running measured pilot on the router."
timeout 50m ssh -F "$work/ssh.conf" pilot-router bash cse291a-pilot/Phase2/aws_pilot_node.sh \
  measure "${private[arm]}" "${private[x86]}" | tee "$work/logs/measurement.log"
