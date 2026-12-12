"""Start the QLoRA job on SageMaker (spot T4) and fetch its results."""

from __future__ import annotations

import io
import json
import tarfile
import time
from pathlib import Path

import boto3

HERE = Path(__file__).parent
IMAGE = ("763104351884.dkr.ecr.{region}.amazonaws.com/"
         "pytorch-training:2.7.1-gpu-py312-cu128-ubuntu22.04-sagemaker")


def _source_tar() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in ("train.py", "requirements.txt"):
            tar.add(HERE / name, arcname=name)
    return buf.getvalue()


def upload_data(bucket: str, prefix: str, ds_dir: Path, s3=None) -> None:
    s3 = s3 or boto3.client("s3")
    for part in ("train", "valid", "test"):
        s3.upload_file(str(ds_dir / f"{part}.jsonl"), bucket, f"{prefix}/{part}/{part}.jsonl")


def launch(bucket: str, role_arn: str, data_prefix: str, job_name: str, hyper: dict | None = None,
           spot: bool = True, max_minutes: int = 90, region: str = "eu-west-1") -> str:
    s3 = boto3.client("s3", region_name=region)
    src_key = f"train/source/{job_name}/sourcedir.tar.gz"
    s3.put_object(Bucket=bucket, Key=src_key, Body=_source_tar())
    hp = {"sagemaker_program": "train.py",
          "sagemaker_submit_directory": f"s3://{bucket}/{src_key}",
          "sagemaker_region": region, **(hyper or {})}
    sm = boto3.client("sagemaker", region_name=region)
    sm.create_training_job(
        TrainingJobName=job_name,
        AlgorithmSpecification={"TrainingImage": IMAGE.format(region=region),
                                "TrainingInputMode": "File"},
        RoleArn=role_arn,
        HyperParameters={k: json.dumps(v) for k, v in hp.items()},
        InputDataConfig=[{
            "ChannelName": c,
            "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix",
                                            "S3Uri": f"s3://{bucket}/{data_prefix}/{c}/",
                                            "S3DataDistributionType": "FullyReplicated"}},
        } for c in ("train", "valid", "test")],
        OutputDataConfig={"S3OutputPath": f"s3://{bucket}/train/output/"},
        ResourceConfig={"InstanceType": "ml.g4dn.xlarge", "InstanceCount": 1, "VolumeSizeInGB": 50},
        # hard caps on cost: the job is stopped after this long whatever happens
        StoppingCondition={"MaxRuntimeInSeconds": max_minutes * 60,
                           **({"MaxWaitTimeInSeconds": (max_minutes + 30) * 60} if spot else {})},
        EnableManagedSpotTraining=spot,
        Tags=[{"Key": "project", "Value": "fpl-agent"}],
    )
    return job_name


def wait(job_name: str, region: str = "eu-west-1", poll: int = 30) -> dict:
    sm = boto3.client("sagemaker", region_name=region)
    while True:
        d = sm.describe_training_job(TrainingJobName=job_name)
        if d["TrainingJobStatus"] in ("Completed", "Failed", "Stopped"):
            return d
        time.sleep(poll)


def fetch_results(desc: dict, dest: Path) -> Path:
    uri = desc["ModelArtifacts"]["S3ModelArtifacts"]
    bucket, key = uri.replace("s3://", "").split("/", 1)
    dest.mkdir(parents=True, exist_ok=True)
    local = dest / "model.tar.gz"
    boto3.client("s3").download_file(bucket, key, str(local))
    with tarfile.open(local) as tar:
        tar.extractall(dest, filter="data")
    return dest
