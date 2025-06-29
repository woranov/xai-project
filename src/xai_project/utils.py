from collections import defaultdict
from collections.abc import Iterable
from typing import Any

import pandas as pd
import rdflib.term


def extract_label_from_uri(uri: str) -> str:
    """
    Extracts label from graph node URI.

    Ex: http://swrc.ontoware.org/ontology#affiliation -> affiliation

    Args:
        uri (str): The URI of the graph node.
    Returns:
        str: The label extracted from the URI.
    """
    label = uri
    _, _, label = label.rpartition("/")
    _, _, label = label.rpartition("#")

    return label


def try_fix_encoding(
    s: str, to_try: Iterable[str] = ("cp1252", "latin-1", "utf-8")
) -> str:
    # this still fails for some values
    for encoding in to_try:
        try:
            return s.encode(encoding).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return s


def graph_to_dataframe(graph: rdflib.Graph, subject_type: str | None = None):
    """
    Converts an RDF graph to a pandas DataFrame.

    Args:
        graph (rdflib.Graph): RDF graph to convert.
        subject_type (str | None): Filters triples by subject type if provided.
    Returns:
        pd.DataFrame: A DataFrame with index subjects and predicate columns.
    """
    if subject_type:
        filtered_subjects = graph.subjects(
            predicate=rdflib.RDF.type,
            object=rdflib.term.URIRef(subject_type),
        )

        triples = (
            (s, p, o)
            for filtered_subject in filtered_subjects
            for s, p, o in graph.triples((filtered_subject, None, None))
        )
    else:
        triples = graph.triples((None, None, None))

    # { subject: { predicate: [object, ...] } }
    data = defaultdict(lambda: defaultdict(list))

    for s, p, o in triples:
        s, p, o = map(str, (s, p, o))

        p = extract_label_from_uri(p)

        data[s][p].append(o)

    df = pd.DataFrame.from_dict(data, orient="index").rename_axis("subject")

    is_str_list_cols = df.apply(
        # need to skip nans and empty lists
        lambda col: (
            not col.dropna().empty
            and isinstance(col.dropna().iloc[0], list)
            and (
                col.dropna()
                .apply(lambda lst: any(isinstance(el, str) for el in lst))
                .any()
            )
        )
    )
    str_list_cols = is_str_list_cols[is_str_list_cols].index.tolist()

    # fix messed up encoding
    df[str_list_cols] = df[str_list_cols].map(
        lambda str_list: (
            list(map(try_fix_encoding, str_list))
            if isinstance(str_list, list)
            else str_list
        )
    )
    return df


def flatten_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """
    Flattens dataframe columns that contain one-element lists.

    Args:
        df (pd.DataFrame): The dataframe.
        columns (list[str]): List of column names to flatten.
    Returns:
        pd.DataFrame: Transformed dataframe.
    """

    def flatten(x: pd.Series) -> Any:
        if not isinstance(x, list):
            return x
        if len(x) != 1:
            raise ValueError("column values are expected to have single element")

        return x[0]

    return df.assign(**{column: df[column].apply(flatten) for column in columns})
