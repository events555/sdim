"""
Tasks with T gates at q = 2 (section 19 of sdim/tableau/MAGIC.md): the tests of the magic tasks and of
the exact correction, run at q = 2, and the model that `Task.dem()` gives there.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import test_magic_exact_correction as exact  # noqa: E402
import test_magic_tasks as tasks  # noqa: E402

from shepherd.decoders.pymatching_binarized_qudit_syndromes import MatchingDecoder  # noqa: E402
from shepherd.decoders.union_find import QuditUnionFindDecoder  # noqa: E402
from shepherd.task import Task  # noqa: E402


def test_task_dem_is_the_exact_model_at_q2():
    from sdim.magic import MagicDetectorErrorModel, to_dem
    circuit = tasks.verification(2, 3)
    task = Task(circuit=circuit, decoder="union_find")
    dem = task.dem()
    assert isinstance(dem, MagicDetectorErrorModel) and dem.dimension == 2
    assert dem == to_dem(circuit)
    det, obs = dem.sample(2000, seed=4)
    assert det.shape[0] == 2000 and set(np.unique(det).tolist()) <= {0, 1}


def test_task_picks_the_model_by_its_gates():
    tasks.test_task_picks_the_model_by_its_gates(2)


def test_collect_runs_post_selected_magic_tasks():
    tasks.test_collect_runs_post_selected_magic_tasks(2)


@pytest.mark.parametrize("decoder", [QuditUnionFindDecoder(), MatchingDecoder(edges="generators")],
                         ids=lambda d: type(d).__name__)
def test_exact_correction_of_a_t_free_circuit_is_the_decoder_prediction(decoder):
    exact.test_exact_correction_of_a_t_free_circuit_is_the_decoder_prediction(2, decoder)


def test_only_an_exact_task_has_the_correction_in_its_id():
    exact.test_only_an_exact_task_has_the_correction_in_its_id(2)


def test_collect_runs_exact_tasks_and_their_rows_say_so(tmp_path):
    exact.test_collect_runs_exact_tasks_and_their_rows_say_so(2, tmp_path)
