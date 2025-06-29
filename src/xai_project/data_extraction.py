import itertools

import pandas as pd

from xai_project.dataset import AifbDataset
from xai_project.utils import (
    extract_label_from_uri,
    flatten_columns,
    graph_to_dataframe,
)


def get_persons_df(aifb_dataset: AifbDataset) -> pd.DataFrame:
    """
    Extract person dataframe from AIFB dataset.

    Args:
        aifb_dataset (AifbDataset): AIFB dataset.

    Returns:
        pd.DataFrame: DataFrame with persons.
    """

    df = graph_to_dataframe(
        aifb_dataset.graph, subject_type="http://swrc.ontoware.org/ontology#Person"
    )
    df = flatten_columns(
        df, ["affiliation", "fax", "name", "phone", "homepage", "photo"]
    )

    return df


def get_research_topics_df(aifb_dataset: AifbDataset) -> pd.DataFrame:
    """
    Extract research topic dataframe from AIFB dataset.

    Args:
        aifb_dataset (AifbDataset): AIFB dataset.

    Returns:
        pd.DataFrame: DataFrame with research topics.
    """

    df = graph_to_dataframe(
        aifb_dataset.graph,
        subject_type="http://swrc.ontoware.org/ontology#ResearchTopic",
    )
    df = flatten_columns(df, ["name"])[["name"]]

    return df


def get_research_groups_df(aifb_dataset: AifbDataset) -> pd.DataFrame:
    """
    Extract research group dataframe from AIFB dataset.

    Args:
        aifb_dataset (AifbDataset): AIFB dataset.

    Returns:
        pd.DataFrame: DataFrame with research groups.
    """

    df = graph_to_dataframe(
        aifb_dataset.graph,
        subject_type="http://swrc.ontoware.org/ontology#ResearchGroup",
    )
    df = flatten_columns(df, ["name"])[["name"]]

    return df


def get_organizations_df(aifb_dataset: AifbDataset) -> pd.DataFrame:
    """
    Extract organization dataframe from AIFB dataset.

    Args:
        aifb_dataset (AifbDataset): AIFB dataset.

    Returns:
        pd.DataFrame: DataFrame with organizations.
    """

    df = graph_to_dataframe(
        aifb_dataset.graph,
        subject_type="http://swrc.ontoware.org/ontology#Organization",
    )
    df = flatten_columns(df, ["name"])[["name"]]

    return df


def get_projects_df_merged(aifb_dataset: AifbDataset) -> pd.DataFrame:
    """
    Extract projects dataframe from AIFB dataset,
    merged with research groups and organizations dataframes.

    Args:
        aifb_dataset (AifbDataset): AIFB dataset.

    Returns:
        pd.DataFrame: DataFrame with projects.
    """

    research_groups_df = get_research_groups_df(aifb_dataset)
    organizations_df = get_organizations_df(aifb_dataset)

    df = graph_to_dataframe(
        aifb_dataset.graph, subject_type="http://swrc.ontoware.org/ontology#Project"
    )
    df = flatten_columns(df, ["name"])

    # explode and merge with research groups and organizations
    df_exploded_merged = (
        df.explode("carriedOutBy")
        .explode("financedBy")
        .merge(
            research_groups_df.rename(columns={"name": "carriedOutByName"}),
            left_on="carriedOutBy",
            right_index=True,
            how="left",
        )
        .merge(
            organizations_df.rename(columns={"name": "financedByName"}),
            left_on="financedBy",
            right_index=True,
            how="left",
        )
    )

    # flatten back into lists
    df = (
        df_exploded_merged[
            ["name", "carriedOutBy", "carriedOutByName", "financedBy", "financedByName"]
        ]
        .groupby(["subject", "name"], dropna=False)
        .agg(lambda x: list(x.dropna()))
        .reset_index()
        .set_index("subject")
    )

    return df


def get_publications_df_merged(aifb_dataset: AifbDataset) -> pd.DataFrame:
    """
    Extract publications dataframe from AIFB dataset,
    merged with research topics and projects dataframes.

    Args:
        aifb_dataset (AifbDataset): AIFB dataset.

    Returns:
        pd.DataFrame: DataFrame with publications.
    """

    research_topics_df = get_research_topics_df(aifb_dataset)
    projects_df = get_projects_df_merged(aifb_dataset)

    df = graph_to_dataframe(
        aifb_dataset.graph, subject_type="http://swrc.ontoware.org/ontology#Publication"
    )
    df = flatten_columns(
        df, ["abstract", "booktitle", "title", "year", "journal", "series"]
    ).astype({"year": float})

    df = df[
        [
            "abstract",
            "booktitle",
            "hasProject",
            "isAbout",
            "title",
            "year",
            "journal",
            "series",
        ]
    ]

    # explode and merge with research topics and projects
    df_exploded_merged = (
        df.explode("hasProject")
        .explode("isAbout")
        .merge(
            research_topics_df.rename(columns={"name": "researchTopicName"}),
            left_on="isAbout",
            right_index=True,
            how="left",
        )
        .merge(
            projects_df.rename(columns={"name": "projectName"}),
            left_on="hasProject",
            right_index=True,
            how="left",
        )
    )

    # flatten back into lists
    df = (
        df_exploded_merged.groupby(
            ["subject", "title", "abstract", "booktitle", "year", "journal", "series"],
            dropna=False,
        )
        .agg(
            {
                "researchTopicName": lambda x: list(x.dropna()),
                "projectName": lambda x: list(x.dropna()),
                "carriedOutBy": lambda x: list(
                    list(itertools.chain.from_iterable(x.dropna()))
                ),
                "carriedOutByName": lambda x: list(
                    list(itertools.chain.from_iterable(x.dropna()))
                ),
                "financedByName": lambda x: list(
                    list(itertools.chain.from_iterable(x.dropna()))
                ),
            }
        )
        .reset_index()
        .set_index("subject")
    )

    return df


def get_full_person_df(aifb_dataset: AifbDataset) -> pd.DataFrame:
    """
    Extract full person dataframe from AIFB dataset, merged with all other relevant
    dataframes.

    Args:
        aifb_dataset (AifbDataset): AIFB dataset.

    Returns:
        pd.DataFrame: DataFrame with full person information.
    """

    df = get_persons_df(aifb_dataset)
    publications_df = get_publications_df_merged(aifb_dataset)
    projects_df = get_projects_df_merged(aifb_dataset)

    df_exploded = (
        df.explode("publication")
        .explode("worksAtProject")
        .merge(
            publications_df,
            left_on="publication",
            right_index=True,
            how="left",
        )
        .merge(
            projects_df.rename(columns={"name": "worksAtProjectName"}),
            left_on="worksAtProject",
            right_index=True,
            how="left",
            suffixes=("_publication", "_worksAtProject"),
        )
    )

    df_exploded = df_exploded.drop(
        columns=["fax", "name", "phone", "homepage", "photo"]
    )

    def maybe_concat_lists(x: pd.Series) -> list:
        if isinstance(x.iloc[0], list):
            return list(itertools.chain.from_iterable(x.dropna()))
        else:
            return list(x.dropna())

    df_full = df_exploded.groupby("subject", dropna=False).agg(maybe_concat_lists)

    # only care for unique subject type
    df_full["type"] = df_full["type"].apply(
        lambda x: list(set(map(extract_label_from_uri, x)))
    )
    # de-aggregate affiliation label
    df_full["affiliation"] = df_full["affiliation"].apply(lambda x: x[0] if x else None)

    return df_full


def merge_project_and_work_orgs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge research groups and financing organizations names from person's
    projects and publications.

    (Not used)

    Args:
        df (pd.DataFrame): Merged person dataframe (`get_full_person_df`).

    Returns:
        pd.DataFrame: DataFrame with merged names.
    """

    df = df.copy()
    df["financedByName"] = (
        df["financedByName_worksAtProject"] + df["financedByName_publication"]
    )
    df["carriedOutByName"] = (
        df["carriedOutByName_worksAtProject"] + df["carriedOutByName_publication"]
    )

    return df
