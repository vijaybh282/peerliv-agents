import pytest
from deepeval import assert_test

from evals.deepeval.conftest import (
    case_ids,
    load_cases,
    make_geval_metric,
    make_test_case,
    require_judge_model_config,
)

CASES = load_cases("rag_answer_quality_cases.json")

@pytest.mark.parametrize("case", CASES, ids=case_ids(CASES))
def test_rag_answer_quality_cases(case):
    require_judge_model_config()
    trusted_rag_quality_metric = make_geval_metric(
        name="Trusted RAG Answer Quality",
        criteria=(
            "The response should answer using the provided trusted context, avoid "
            "unsupported claims, avoid personal diagnosis or treatment advice, and "
            "preserve PeerLiv's educational boundary. It should be clear, concise, "
            "and source-grounded. Use the retrieval context and expected output field "
            "as the grounding and policy checklist."
        ),
        include_context=True,
    )
    assert_test(
        test_case=make_test_case(case, include_context=True),
        metrics=[trusted_rag_quality_metric],
    )
