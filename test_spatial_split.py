
import unittest
import numpy as np
import pandas as pd

from src.data.spatial_split import (
    spatial_block_split,
    leave_one_station_out,
)



class TestSpatialSplit(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "station_id": [
                "S1", "S1",
                "S2", "S2",
                "S3", "S3",
                "S4", "S4",
                "S5", "S5",
            ],
            "x_m": [
                100, 110,
                1200, 1210,
                2400, 2410,
                3600, 3610,
                4800, 4810,
            ],
            "y_m": [
                100, 110,
                100, 110,
                100, 110,
                100, 110,
                100, 110,
            ],
        })

    def test_spatial_block_split(self):
        train_idx, test_idx = spatial_block_split(
            self.df,
            block_size_m=500,
            test_size=0.2,
            random_state=42,
        )

        self.assertGreater(len(train_idx), 0)
        self.assertGreater(len(test_idx), 0)

        self.assertEqual(
            len(train_idx) + len(test_idx),
            len(self.df),
        )

    def test_no_block_leakage(self):
        train_idx, test_idx = spatial_block_split(
            self.df,
            block_size_m=500,
            test_size=0.2,
            random_state=42,
        )

        train_blocks = set(
            zip(
                np.floor(self.df.iloc[train_idx]["x_m"] / 500),
                np.floor(self.df.iloc[train_idx]["y_m"] / 500),
            )
        )

        test_blocks = set(
            zip(
                np.floor(self.df.iloc[test_idx]["x_m"] / 500),
                np.floor(self.df.iloc[test_idx]["y_m"] / 500),
            )
        )

        self.assertEqual(len(train_blocks & test_blocks), 0)

    def test_no_station_leakage(self):
        train_idx, test_idx = spatial_block_split(
            self.df,
            block_size_m=500,
            test_size=0.2,
            random_state=42,
        )

        train_stations = set(
            self.df.iloc[train_idx]["station_id"]
        )

        test_stations = set(
            self.df.iloc[test_idx]["station_id"]
        )

        self.assertEqual(len(train_stations & test_stations), 0)

    def test_reproducibility(self):
        train1, test1 = spatial_block_split(
            self.df,
            block_size_m=500,
            random_state=42,
        )

        train2, test2 = spatial_block_split(
            self.df,
            block_size_m=500,
            random_state=42,
        )

        np.testing.assert_array_equal(train1, train2)
        np.testing.assert_array_equal(test1, test2)

    def test_loso(self):
        folds = list(
            leave_one_station_out(self.df)
        )

        self.assertEqual(len(folds), 5)

        for station_id, train_idx, test_idx in folds:

            train_stations = set(
                self.df.iloc[train_idx]["station_id"]
            )

            test_stations = set(
                self.df.iloc[test_idx]["station_id"]
            )

            self.assertEqual(test_stations, {station_id})
            self.assertNotIn(station_id, train_stations)


if __name__ == "__main__":
    unittest.main()
