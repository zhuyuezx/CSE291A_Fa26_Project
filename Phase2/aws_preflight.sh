#!/usr/bin/env bash
# Run in AWS CloudShell to qualify the pilot or a larger fleet without launching.
set -euo pipefail
export AWS_PAGER=""

region=${1:-us-west-2}
zone=${2:-us-west-2a}
fleet=${3:-pilot}
distro=${4:-ubuntu}
case $fleet in
  pilot) endpoints=(c7g.xlarge c7i.xlarge c7g.medium) ;;
  three) endpoints=(c7g.xlarge c7i.xlarge c7g.large c7g.medium) ;;
  four) endpoints=(c7g.xlarge c7i.xlarge c7g.large c7i.large c7g.medium) ;;
  *) echo "Choose pilot, three, or four." >&2; exit 2 ;;
esac
case $distro in
  ubuntu|al2023) ;;
  *) echo "Choose ubuntu or al2023." >&2; exit 2 ;;
esac

aws service-quotas get-service-quota --region "$region" \
  --service-code ec2 --quota-code L-1216C47A --query 'Quota.Value' --output text

# This list includes only instance type and CPU counts. The quota is shared.
aws ec2 describe-instances --region "$region" \
  --filters Name=instance-state-name,Values=running \
  --query 'Reservations[].Instances[].[InstanceType,CpuOptions.CoreCount,CpuOptions.ThreadsPerCore]' \
  --output table

failure=0
for type in "${endpoints[@]}"; do
  offered=$(aws ec2 describe-instance-type-offerings --region "$region" \
    --location-type availability-zone --filters "Name=location,Values=$zone" \
    "Name=instance-type,Values=$type" --query 'length(InstanceTypeOfferings)' --output text)
  if [[ "$offered" != "1" ]]; then
    echo "$type $zone: unavailable"
    failure=1
    continue
  fi
  arch=arm64
  if [[ "$type" == c7i.* ]]; then arch=x86_64; fi
  if [[ "$distro" == ubuntu ]]; then
    ubuntu_arch=$arch
    if [[ "$arch" == x86_64 ]]; then ubuntu_arch=amd64; fi
    ami="resolve:ssm:/aws/service/canonical/ubuntu/server/noble/stable/current/$ubuntu_arch/hvm/ebs-gp3/ami-id"
  else
    ami="resolve:ssm:/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-$arch"
  fi
  result=$(aws ec2 run-instances --dry-run --region "$region" \
    --placement "AvailabilityZone=$zone" --count 1 --instance-type "$type" \
    --image-id "$ami" 2>&1) || true
  case "$result" in
    *DryRunOperation*) echo "$type $zone: DryRunOperation" ;;
    *UnauthorizedOperation*|*AccessDenied*) echo "$type $zone: permission denied"; failure=1 ;;
    *) echo "$type $zone: dry-run returned an unexpected result"; failure=1 ;;
  esac
done
exit "$failure"
