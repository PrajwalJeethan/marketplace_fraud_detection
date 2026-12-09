import re
from functools import lru_cache

from ..config import (
    ASSESSMENTS,
    MODEL_ID,
)
from .ollama_classifier import OllamaClassifier


@lru_cache(maxsize=1)
def get_classifier():
    return OllamaClassifier()


def split_speaker_turns(text):
    markers = list(
        re.finditer(r"(?im)^\s*(?:buyer|seller)\s*:\s*", text)
    )
    if len(markers) < 2:
        return []
    return [
        text[marker.start():markers[index + 1].start()].strip()
        if index + 1 < len(markers)
        else text[marker.start():].strip()
        for index, marker in enumerate(markers)
    ]


def classify_texts(texts, classifier):
    classifier_inputs = []
    input_groups = []
    for text in texts:
        turns = split_speaker_turns(text)
        input_groups.append([text, *turns] if turns else [text])
        classifier_inputs.extend(input_groups[-1])

    results = classifier.score_texts(classifier_inputs)
    if len(results) != len(classifier_inputs):
        raise RuntimeError("The classifier returned an unexpected number of results.")

    assessment_ranks = {assessment: rank for rank, assessment in enumerate(ASSESSMENTS)}
    grouped_results = []
    result_offset = 0
    for group in input_groups:
        group_results = results[result_offset:result_offset + len(group)]
        assessment = max(
            (result["assessment"] for result in group_results),
            key=assessment_ranks.__getitem__,
        )
        risk_patterns = []
        for result in group_results:
            for pattern in result["risk_patterns"]:
                if pattern not in risk_patterns:
                    risk_patterns.append(pattern)
        grouped_results.append(
            {
                "assessment": assessment,
                "risk_patterns": risk_patterns[:5],
            }
        )
        result_offset += len(group)
    return grouped_results


def analyze_listing(text, classifier=None):
    classifier = classifier or get_classifier()
    result = classify_texts([text], classifier)[0]
    disclaimer = (
        "This qualitative assessment is a language-model judgment, not a "
        "verified fraud finding. It can miss scams or flag legitimate messages. "
        "Review the original message and decide for yourself."
    )
    return {
        "assessment": result["assessment"],
        "risk_patterns": result["risk_patterns"],
        "model": MODEL_ID,
        "disclaimer": disclaimer,
    }


def explain_with_llm(text, assessment, risk_patterns, classifier=None):
    classifier = classifier or get_classifier()
    explanation = classifier.generate_explanation(
        text,
        assessment,
        risk_patterns,
    )
    return {
        "available": True,
        "method": "LLM-generated post-hoc explanation",
        "assessment": assessment,
        "summary": explanation["summary"],
        "evidence": explanation["evidence"],
    }


def explain_with_lime(text, assessment, risk_patterns, classifier=None):
    from .explainability import explain_with_lime as explain

    classifier = classifier or get_classifier()
    return explain(text, assessment, classifier)


def explain_with_shap(text, assessment, risk_patterns, classifier=None):
    from .explainability import explain_with_shap as explain

    classifier = classifier or get_classifier()
    return explain(text, assessment, classifier)
