import itertools
import re
from collections.abc import Callable, Sequence
from typing import Any, Self

import numpy as np
import numpy.typing as npt
import pandas as pd
from nltk import WordNetLemmatizer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import FunctionTransformer
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.utils.validation import check_is_fitted


class CombineColumnsTranformer(BaseEstimator, TransformerMixin):
    """
    Combines multiple columns of lists into a single column of lists.
    """

    def __init__(self, columns: list[str], out_name: str, drop: bool = True):
        """
        Args:
            columns (list[str]): List of column names to combine.
            out_name (str): Name of the output column.
            drop (bool): Whether to drop the original columns during transformation.
        """

        self.columns = columns
        self.out_name = out_name
        self.drop = drop
        self._df_cols = None
        self._fitted = False

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        self._df_cols = X.columns
        self._fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self)

        X = X.copy()

        def agg(row: pd.Series) -> Any:
            assert all(isinstance(v, list) for v in row.values)
            return sum(row.values, [])

        X[self.out_name] = X[self.columns].apply(agg, axis=1)

        if self.drop:
            X = X.drop(columns=self.columns)

        return X

    def get_feature_names_out(
        self, input_features: Sequence[str] | None = None
    ) -> np.ndarray:
        check_is_fitted(self)
        assert self._df_cols is not None

        feats = list(input_features) if input_features is not None else self._df_cols

        return np.asarray(
            [feat for feat in feats if (not self.drop or feat not in self.columns)]
            + [self.out_name]
        )

    def __sklearn_is_fitted__(self) -> bool:
        return self._fitted


class DescribeListColumnsTransformer(BaseEstimator, TransformerMixin):
    """
    Encode list columns via aggregation methods.
    """

    def __init__(
        self,
        methods: Sequence[Callable[[list], Any]] = (np.mean, np.std, len),
        fillna: float = 0.0,
    ):
        """
        Args:
            methods (Sequence[Callable[[list], Any]]):
              List of aggregation functions to apply. Output column names will be
              calculated like `{col_name}_{method.__name__}`.
            fillna (float): Value to use for missing data.
        """

        self.fillna = fillna
        self.methods = methods
        self._df_cols = None
        self._fitted = False

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        self._df_cols = X.columns
        self._fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self)
        assert self._df_cols is not None

        data = {}

        for col, method in itertools.product(self._df_cols, self.methods):
            meth_name = method.__name__
            data[f"{col}_{meth_name}"] = X[col].apply(
                lambda x, m: m(x) if isinstance(x, list) and x else self.fillna,
                m=method,
            )

        return pd.DataFrame(data, index=X.index)

    def get_feature_names_out(
        self, input_features: Sequence[str] | None = None
    ) -> np.ndarray:
        check_is_fitted(self)
        assert self._df_cols is not None

        return np.asarray(
            [
                f"{col}_{method.__name__}"
                for col, method in itertools.product(self._df_cols, self.methods)
            ]
        )

    def __sklearn_is_fitted__(self) -> bool:
        return self._fitted


def _join_list_of_strs(x: pd.Series) -> np.ndarray:
    return x.map(" ".join).values.flatten()  # type: ignore


join_list_of_strs = FunctionTransformer(
    _join_list_of_strs, feature_names_out="one-to-one"
)


def _encode_list_of_str_with_most_common(col: pd.Series) -> pd.Series:
    return col.map(
        lambda lst: str(pd.Series(lst).value_counts().iloc[0])
        if isinstance(lst, list) and lst
        else "MISSING"
    )


encode_list_of_str_with_most_common = FunctionTransformer(
    _encode_list_of_str_with_most_common, feature_names_out="one-to-one"
)


_lemmatizer = WordNetLemmatizer()


def _tokenize(text):
    # match tf-idf tokenizer
    return re.findall(r"\b\w\w+\b", text.casefold())


def _lemmatize(texts):
    return [
        " ".join(_lemmatizer.lemmatize(word) for word in _tokenize(text))
        for text in texts
    ]


lemmatize = FunctionTransformer(_lemmatize, feature_names_out="one-to-one")


class MultiHotEncoder(BaseEstimator, TransformerMixin):
    """
    Copyright bryant1410

    https://github.com/scikit-learn/scikit-learn/issues/11309#issuecomment-1528042914

    Wraps `MultiLabelBinarizer` in a form that can work with `ColumnTransformer`.
    It makes it accept multiple inputs.

    Note that the input `X` has to be a `pandas.DataFrame`.
    """

    def __init__(
        self,
        binarizer_creator: Callable[[], Any] | None = None,
        dtype: npt.DTypeLike | None = None,
    ) -> None:
        self.binarizer_creator = binarizer_creator or MultiLabelBinarizer
        self.dtype = dtype

        self.binarizers = []
        self.categories_ = self.classes_ = []
        self.columns = []

    def fit(self, X: pd.DataFrame, y: Any = None) -> "MultiHotEncoder":
        self.columns = X.columns.to_list()

        for column_name in X:
            binarizer = self.binarizer_creator().fit(X[column_name])
            self.binarizers.append(binarizer)
            self.classes_.append(binarizer.classes_)

        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self)

        if len(self.classes_) != X.shape[1]:
            raise ValueError(
                f"The fit transformer deals with {len(self.classes_)} columns "
                f"while the input has {X.shape[1]}."
            )

        return np.concatenate(
            [
                binarizer.transform(X[c]).astype(self.dtype)
                for c, binarizer in zip(X, self.binarizers, strict=True)
            ],
            axis=1,
        )

    def get_feature_names_out(
        self, input_features: Sequence[str] | None = None
    ) -> np.ndarray:
        check_is_fitted(self)

        cats = self.categories_

        if input_features is None:
            input_features = self.columns
        elif len(input_features) != len(self.categories_):
            raise ValueError(
                f"input_features should have length equal to number of features "
                f"({len(self.categories_)}), got {len(input_features)}"
            )

        return np.asarray(
            [
                input_features[i] + "_" + str(t)
                for i in range(len(cats))
                for t in cats[i]
            ]
        )
