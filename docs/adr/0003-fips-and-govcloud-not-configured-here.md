# ADR 0003: FIPS and GovCloud are not configured here

Status: accepted (2026-12-08)

## Context

Before the Gateway cutover ([ADR 0002](0002-litellm-gateway-is-the-only-model-path.md)) the service
called Amazon Bedrock itself and enforced some of the settings a GovCloud deployment needs:

- `AWS_PARTITION` chose between the commercial partition and `aws-us-gov`.
- In `aws-us-gov` it required a `us-gov-*` region and refused to turn FIPS endpoints off.
- `BEDROCK_USE_FIPS` and `BEDROCK_ENDPOINT_URL` selected or overrode the Bedrock endpoint, and
  FIPS endpoints were selected through botocore's endpoint resolution.
- The model catalog carried separate model ids per partition.
- `GET /health` reported the partition.

Those checks covered how the service's own client chose an endpoint. They never covered the crypto
of the container, and the enforcement was tested only against an offline client.

## Decision

All of that is deleted. The service no longer has a partition, a FIPS switch or an endpoint
override, and it calls no cloud provider. It makes **no FIPS or GovCloud claim**: not for the
traffic between the service and the Gateway, not for the Gateway's traffic to a provider, and not
for the cryptography inside any container image.

The old variable names are refused at startup when set to a non-empty value, with a message that
points at this document. A stale `.env` therefore cannot look as if it still enforces something.
`AWS_REGION` is not refused; it is an ambient variable on many machines and is ignored.

## What verifying a FIPS or GovCloud deployment would take

None of the following has been done or tested here.

1. **The Gateway's Bedrock endpoint configuration.** Which endpoint the Gateway calls (a FIPS
   endpoint in the GovCloud partition, for example) is decided by the Gateway's own configuration,
   not by this service. The cloud example in `docker/litellm/config.bedrock.example.yaml` is
   untested and sets no endpoint.
2. **A validated cryptographic module.** FIPS 140 compliance is a property of the crypto libraries
   in the running images (the Gateway, the app, Postgres) and of their configuration, plus the TLS
   termination in front of them. Compose runs the Gateway over plain `http` on a private network,
   so the service-to-Gateway hop is not encrypted at all in this stack.
3. **A GovCloud model-id check.** Model ids and inference profiles differ by partition. The ids
   carried in the example config came from the former in-code catalog and are unverified; check
   them against the account's model and inference-profile lists in the target partition.

## Consequences

- A reviewer should read the repository as a development and portfolio stack, not as an
  accredited or compliance-ready one.
- A team that needs FIPS or GovCloud has to do the three checks above and add its own tests; the
  deleted checks are in the git history.
