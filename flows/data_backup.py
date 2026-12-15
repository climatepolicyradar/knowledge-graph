"""Flow to deploy an automated backup of Argilla to Huggingface"""

import os
from logging import getLogger

from prefect import flow, task
from requests import exceptions

from knowledge_graph.cloud import get_aws_ssm_param
from knowledge_graph.huggingface import HuggingfaceSession
from knowledge_graph.labelling import ArgillaSession

logger = getLogger(__name__)


@task
def setup_environment():
    """Set up required environment variables from SSM parameters."""

    os.environ["ARGILLA_API_URL"] = get_aws_ssm_param("/Argilla/APIURL")
    os.environ["ARGILLA_API_KEY"] = get_aws_ssm_param("/Argilla/Owner/APIKey")

    os.environ["HF_TOKEN"] = get_aws_ssm_param("/Huggingface/Token")


KNOWLEDGE_GRAPH_COLLECTION = "knowledge-graph-67bf0c90f3d898533e66cfaf"


@flow
def data_backup():
    """Flow to deploy all our static sites."""
    setup_environment()
    argilla_session = ArgillaSession()
    hf_session = HuggingfaceSession()

    error = False
    datasets = argilla_session.get_all_datasets("knowledge-graph")
    for dataset in datasets:
        labelled_passages = argilla_session.get_labelled_passages(
            wikibase_id=dataset.name
        )
        try:
            hf_session.push(dataset.name, labelled_passages)
            hf_session.add_dataset_to_collection(
                dataset.name, KNOWLEDGE_GRAPH_COLLECTION
            )
        except exceptions.ReadTimeout:
            error = True
            logger.warning(
                f"Read timeout while pushing to Huggingface. Skipping dataset {dataset.name}"
            )

    if error:
        raise exceptions.ReadTimeout(
            "Read timeout while pushing to Huggingface. Check logs for details."
        )


if __name__ == "__main__":
    data_backup()
