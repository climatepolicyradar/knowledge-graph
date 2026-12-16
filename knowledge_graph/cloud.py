import os
from collections.abc import Callable
from enum import Enum
from typing import Any, Optional

import aioboto3
import aioboto3.session
import boto3
import boto3.session
import botocore
import botocore.client
import typer
from pydantic import BaseModel, Field

from knowledge_graph.identifiers import WikibaseID

PROJECT_NAME = "knowledge-graph"

# Metadata describing a classifier's compute requirements (e.g. {"gpu": True}).
type ComputeEnvironment = dict[str, str | int | bool]


class Namespace(BaseModel):
    """Hierarchy we use: CPR / {concept} / {classifier}"""

    project: WikibaseID = Field(
        ...,
        description="The name of the W&B project, which is the concept ID",
    )
    entity: str = Field(
        ...,
        description="The name of the W&B entity",
    )


class AwsEnv(str, Enum):
    """The only available AWS environments."""

    labs = "labs"
    sandbox = "sandbox"
    staging = "staging"
    production = "prod"

    def __str__(self):
        """Return a string representation"""
        return self.value

    @classmethod
    def _missing_(cls, value):
        if value == "dev":
            return cls.staging
        if value == "production":
            return cls.production


VALID_FROM_TO_TRANSITIONS = [
    (AwsEnv.sandbox, AwsEnv.labs),
    (AwsEnv.sandbox, AwsEnv.staging),
    (AwsEnv.labs, AwsEnv.staging),
    (AwsEnv.staging, AwsEnv.production),
]


def throw_not_logged_in(aws_env: AwsEnv):
    """Raise a typer.BadParameter exception for a not logged in AWS environment."""
    raise typer.BadParameter(
        f"you're not logged into {aws_env.value}. Do `aws sso --login {aws_env.value}`"
    )


def validate_transition(from_aws_env: AwsEnv, to_aws_env: AwsEnv) -> None:
    if (from_aws_env, to_aws_env) not in VALID_FROM_TO_TRANSITIONS:
        raise ValueError(
            f"cannot deploy from {from_aws_env.value} → {to_aws_env.value}"
        )


def generate_deployment_name(flow_name: str, aws_env: AwsEnv):
    project_initials = "".join([i[0] for i in PROJECT_NAME.split("-")])
    return f"{project_initials}-{flow_name}-{aws_env}"


def function_to_flow_name(fn: Callable[..., Any]) -> str:
    return fn.__name__.replace("_", "-")


def get_session(aws_env: AwsEnv) -> boto3.session.Session:
    """Create an AWS session using the specified AWS environment."""
    return boto3.Session(profile_name=aws_env.value)


def get_async_session(
    aws_env: Optional[AwsEnv],
    region_name: str = "eu-west-1",
) -> aioboto3.session.Session:
    """
    Create an async AWS session.

    Uses the specified AWS environment and region.
    """
    use_aws_profiles: bool = (
        os.environ.get("USE_AWS_PROFILES", "false").lower() == "true"
    )
    if not use_aws_profiles:
        aws_env = None

    match aws_env:
        case None:
            return aioboto3.Session(region_name=region_name)

        case aws_env:
            return aioboto3.Session(profile_name=aws_env.value, region_name=region_name)


def get_s3_client(
    aws_env: Optional[AwsEnv],
    region_name: str,
) -> botocore.client.BaseClient:
    """
    Create an AWS S3 client.

    Uses the specified AWS environment and region.
    """
    use_aws_profiles: bool = (
        os.environ.get("USE_AWS_PROFILES", "false").lower() == "true"
    )
    if not use_aws_profiles:
        aws_env = None

    match aws_env:
        case None:
            return boto3.client("s3", region_name=region_name)

        case aws_env:
            session = get_session(aws_env)
            return session.client("s3", region_name=region_name)


def parse_aws_env(value: str) -> str:
    """
    Parse a string a string as a possible enum value.

    We rely on a somewhat custom enum, to allow `"dev"`|`"staging"` for
    `staging`.
    """
    try:
        # This would convert `"dev"` to `AwsEnv.staging`.
        #
        # The raw value is returned, since we can't return an `AwsEnv` from
        # this function.
        return AwsEnv(value).value
    except ValueError as e:
        if "is not a valid AwsEnv" in str(e):
            valid = ", ".join([f"'{env.value}'" for env in AwsEnv])
            raise ValueError(f"'{value}' is not one of {valid}.")
        else:
            raise ValueError(str(e))


def get_sts_client(
    aws_env: Optional[AwsEnv],
) -> botocore.client.BaseClient:
    """
    Create an AWS STS client.

    Uses the specified AWS environment.
    """
    use_aws_profiles: bool = (
        os.environ.get("USE_AWS_PROFILES", "false").lower() == "true"
    )
    if not use_aws_profiles:
        aws_env = None

    match aws_env:
        case None:
            return boto3.client("sts")

        case aws_env:
            session = get_session(aws_env)
            return session.client("sts")


def get_ssm_client(
    aws_env: Optional[AwsEnv],
    region_name: str = "eu-west-1",
) -> botocore.client.BaseClient:
    """
    Create an AWS SSM client.

    Uses the specified AWS environment and region.
    """
    use_aws_profiles: bool = (
        os.environ.get("USE_AWS_PROFILES", "false").lower() == "true"
    )
    if not use_aws_profiles:
        aws_env = None

    match aws_env:
        case None:
            return boto3.client("ssm", region_name=region_name)

        case aws_env:
            session = get_session(aws_env)
            return session.client("ssm", region_name=region_name)


def get_aws_ssm_param(
    param_name: str,
    aws_env: Optional[AwsEnv] = None,
    region_name: str = "eu-west-1",
) -> str:
    """Retrieve a parameter from AWS SSM."""
    ssm = get_ssm_client(aws_env, region_name)
    response = ssm.get_parameter(Name=param_name, WithDecryption=True)  # pyright: ignore[reportAttributeAccessIssue]

    return response["Parameter"]["Value"]


def is_logged_in(aws_env: AwsEnv, use_aws_profiles: bool) -> bool:
    """Check if the user is logged in to the specified AWS environment."""
    try:
        aws_env_as_profile = aws_env if use_aws_profiles else None

        sts = get_sts_client(aws_env_as_profile)
        sts.get_caller_identity()  # pyright: ignore[reportAttributeAccessIssue]

        return True
    except (
        botocore.exceptions.ClientError,  # type: ignore
        botocore.exceptions.NoCredentialsError,  # type: ignore
        botocore.exceptions.SSOTokenLoadError,  # type: ignore
    ) as e:
        print(f"determining that not logged in due to exception: {e}")
        return False
