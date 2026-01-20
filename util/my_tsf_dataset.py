import inspect
import json
import logging
from typing import List

import numpy as np

from basicts.data.simple_tsf_dataset import TimeSeriesForecastingDataset


class MyTimeSeriesForecastingDataset(TimeSeriesForecastingDataset):
    def __init__(self,
                 dataset_name: str,
                 train_val_test_ratio: List[float],
                 mode: str,
                 input_len: int,
                 output_len: int,
                 overlap: bool = False,
                 logger: logging.Logger = None) -> None:
        super().__init__(dataset_name, train_val_test_ratio, mode, input_len, output_len, overlap, logger)

    def _load_data(self) -> np.ndarray:
        try:
            data = np.memmap(self.data_file_path, dtype='float32', mode='r', shape=tuple(self.description['shape']))
        except (FileNotFoundError, ValueError) as e:
            raise ValueError(f'Error loading data file: {self.data_file_path}') from e

        self.all_data = data.copy()

        total_len = len(data)
        valid_len = int(total_len * self.train_val_test_ratio[1])
        test_len = int(total_len * self.train_val_test_ratio[2])
        train_len = total_len - valid_len - test_len

        # Automatically configure the overlap parameter
        minimal_len = self.input_len + self.output_len
        if minimal_len > {'train': train_len, 'valid': valid_len, 'test': test_len}[self.mode]:
            self.overlap = True  # Enable overlap when the train, validation, or test set is too short
            current_frame = inspect.currentframe()
            file_name = inspect.getfile(current_frame)
            line_number = current_frame.f_lineno - 7
            dataset = {'train': 'Training', 'valid': 'Validation', 'test': 'Test'}[self.mode]
            if self.logger is not None:
                self.logger.info(
                    f'{dataset} dataset is too short, enabling overlap. See details in {file_name} at line {line_number}.')
            else:
                print(
                    f'{dataset} dataset is too short, enabling overlap. See details in {file_name} at line {line_number}.')

        self.begin_index = 0
        self.end_index = total_len
        if self.mode == 'train':
            offset = self.output_len if self.overlap else 0
            self.end_index = train_len + offset
            return data[:train_len + offset].copy()
        elif self.mode == 'valid':
            offset_left = self.input_len - 1 if self.overlap else 0
            offset_right = self.output_len if self.overlap else 0
            self.begin_index = train_len - offset_left
            self.end_index = train_len + valid_len + offset_right
            return data[train_len - offset_left: train_len + valid_len + offset_right].copy()
        else:  # self.mode == 'test'
            offset = self.input_len - 1 if self.overlap else 0
            self.begin_index = train_len + valid_len - offset
            return data[train_len + valid_len - offset:].copy()

    def __getitem__(self, index: int) -> dict:
        """
        Retrieves a sample from the dataset at the specified index, considering both the input and output lengths.

        Args:
            index (int): The index of the desired sample in the dataset.

        Returns:
            dict: A dictionary containing 'inputs' and 'target', where both are slices of the dataset corresponding to
                  the historical input data and future prediction data, respectively.
        """
        history_data = self.data[index:index + self.input_len]
        future_data = self.data[index + self.input_len:index + self.input_len + self.output_len]
        index_all = index + self.begin_index
        index_predict_begin = index_all + self.input_len
        history_data_list = []
        for i in range(1, 8):  # 1, 2, 3, 4, 5, 6, 7
            index_predict_history_i = index_predict_begin - 288 * i
            history_data_i_begin_index = index_predict_history_i - self.output_len
            history_data_i_end_index = index_predict_history_i + self.output_len
            if history_data_i_begin_index >= 0:
                history_data_i = self.all_data[history_data_i_begin_index: history_data_i_end_index]
                history_data_list.append(history_data_i)
        history_day_num = len(history_data_list)
        zero_pad_data = np.zeros((self.output_len * 2, future_data.shape[1], future_data.shape[2]))
        for i in range(7 - history_day_num):
            history_data_list.append(zero_pad_data)
        history_data_list = np.concat(history_data_list, axis=0, dtype=history_data.dtype)  # [7*24, N, 1]

        return {'inputs': history_data,
                'target': future_data,
                'index': index_all,
                'history_data_list': history_data_list,
                'history_day_num': history_day_num,
                }
