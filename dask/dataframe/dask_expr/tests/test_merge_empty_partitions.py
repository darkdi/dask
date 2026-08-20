import pandas as pd

from dask import delayed
from dask.dataframe.dask_expr import from_delayed
from dask.dataframe.dask_expr.tests._util import assert_eq


def test_left_merge_empty_right_partitions_uses_right_index():
    left_meta = pd.DataFrame(index=pd.Index([], dtype=str))
    left = from_delayed(
        [
            delayed(pd.DataFrame(index=["A"])),
            delayed(pd.DataFrame(index=["B", "C"])),
        ],
        divisions=("A", "B", "C"),
        meta=left_meta,
    )

    empty = pd.DataFrame(
        {
            "id": pd.Series([], dtype=str),
            "value": pd.Series([], dtype=int),
        },
        index=pd.Index([], dtype=str),
    )
    right = from_delayed(
        [
            delayed(empty),
            delayed(empty),
            delayed(pd.DataFrame({"id": ["A"], "value": [1]}, index=["AAA"])),
            delayed(pd.DataFrame({"id": ["B"], "value": [2]}, index=["BBB"])),
        ],
        meta=empty,
    )

    result = left.merge(right, how="left", left_index=True, right_on="id")
    expected = left.compute().merge(
        right.compute(), how="left", left_index=True, right_on="id"
    )

    assert_eq(result, expected)
