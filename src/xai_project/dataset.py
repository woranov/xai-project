import urllib.request
import zipfile
from pathlib import Path
from typing import NamedTuple

import pandas as pd
import rdflib

from xai_project import BASE_DIR

DATA_DIR = BASE_DIR / "data"


class AifbDataset(NamedTuple):
    graph: rdflib.Graph
    train_set: pd.DataFrame
    test_set: pd.DataFrame


def download_dgl_dataset(name: str, dest_dir: Path = DATA_DIR) -> Path:
    """
    Downloads an rdf dataset from dgl.ai. 

    Args:
        name (str): Name of the dataset to download.
        dest_dir (Path): Directory to save the dataset.
    Returns:
        Path: Path to the downloaded dataset.
    """

    out_dir = dest_dir / name

    if out_dir.exists():
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)

    saved_path, _ = urllib.request.urlretrieve(
        f"https://data.dgl.ai/dataset/rdf/{name}.zip", filename=DATA_DIR / f"{name}.zip"
    )

    with zipfile.ZipFile(saved_path, "r") as zip_file:
        zip_file.extractall(out_dir)

    return out_dir


def get_aifb_dataset(data_dir: Path = DATA_DIR) -> AifbDataset:
    """
    Retrieves the AIFB dataset. Will automatically download if not cached.

    Args:
        data_dir (Path): Directory to save the dataset.
    Returns:
        AifbDataset: The AIFB dataset.
    """

    dataset_dir = download_dgl_dataset("aifb-hetero", dest_dir=data_dir)

    graph = rdflib.Graph()
    graph.parse(dataset_dir / "aifbfixed_complete.n3", format="n3")

    train_set = pd.read_csv(
        dataset_dir / "trainingSet.tsv",
        sep="\t",
    )
    test_set = pd.read_csv(
        dataset_dir / "testSet.tsv",
        sep="\t",
    )

    return AifbDataset(graph=graph, train_set=train_set, test_set=test_set)
