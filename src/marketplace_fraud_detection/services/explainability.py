import re

import numpy as np

from ..config import ASSESSMENTS


_LIME_NUM_SAMPLES = 32
_LIME_MAX_FEATURES = 10
_SHAP_MAX_FEATURES = 20
_SHAP_NUM_SAMPLES = 64


def _class_index(assessment):
    try:
        return ASSESSMENTS.index(assessment)
    except ValueError as error:
        raise ValueError("The assessment is not supported for explanation.") from error


def _hard_label_indicators(texts, classifier):
    results = classifier.score_texts(list(texts))
    if len(results) != len(texts):
        raise RuntimeError("The classifier returned an unexpected number of results.")
    return np.asarray(
        [
            [1.0 if result["assessment"] == label else 0.0 for label in ASSESSMENTS]
            for result in results
        ],
        dtype=float,
    )


def _feature_result(method, assessment, features, limitation):
    ranked_features = sorted(features, key=lambda item: abs(item["weight"]), reverse=True)
    return {
        "method": method,
        "assessment": assessment,
        "features": [
            {
                "text": str(feature["text"])[:160],
                "weight": round(float(feature["weight"]), 4),
                "direction": (
                    "supports this assessment"
                    if feature["weight"] > 0
                    else "weighs against this assessment"
                    if feature["weight"] < 0
                    else "no directional effect"
                ),
            }
            for feature in ranked_features[:_LIME_MAX_FEATURES]
        ],
        "limitation": limitation,
    }


def explain_with_lime(text, assessment, classifier):
    from lime.lime_text import LimeTextExplainer

    target_index = _class_index(assessment)
    explainer = LimeTextExplainer(
        class_names=list(ASSESSMENTS),
        random_state=0,
    )
    explanation = explainer.explain_instance(
        text,
        lambda samples: _hard_label_indicators(samples, classifier),
        labels=(target_index,),
        num_features=_LIME_MAX_FEATURES,
        num_samples=_LIME_NUM_SAMPLES,
    )
    features = [
        {"text": feature, "weight": weight}
        for feature, weight in explanation.as_list(label=target_index)
    ]
    return _feature_result(
        "LIME local text explanation",
        assessment,
        features,
        (
            "LIME estimates which words influence this model's current "
            "qualitative assessment by perturbing the input. It is an "
            "approximation based on hard labels, not calibrated probabilities, "
            "not independent evidence, or proof of fraud."
        ),
    )


def _shap_feature_groups(text):
    tokens = re.findall(r"\S+", text)
    if len(tokens) <= _SHAP_MAX_FEATURES:
        return tokens, list(range(len(tokens)))
    visible = tokens[:_SHAP_MAX_FEATURES - 1]
    return visible + [" ".join(tokens[_SHAP_MAX_FEATURES - 1:])], [
        *range(_SHAP_MAX_FEATURES - 1),
        _SHAP_MAX_FEATURES - 1,
    ]


def explain_with_shap(text, assessment, classifier):
    import shap

    target_index = _class_index(assessment)
    tokens, groups = _shap_feature_groups(text)
    feature_count = len(tokens)
    if feature_count == 0:
        raise ValueError("Text must contain at least one token to explain.")

    def predict(mask_matrix):
        perturbed_texts = []
        for mask in np.asarray(mask_matrix):
            included = [
                token
                for token, group in zip(tokens, groups)
                if mask[group] > 0
            ]
            perturbed_texts.append(" ".join(included))
        return _hard_label_indicators(perturbed_texts, classifier)[:, target_index]

    background = np.zeros((1, feature_count), dtype=float)
    samples = np.ones((1, feature_count), dtype=float)
    explainer = shap.KernelExplainer(predict, background)
    values = np.asarray(
        explainer.shap_values(
            samples,
            nsamples=min(_SHAP_NUM_SAMPLES, max(2 * feature_count + 2, 32)),
            rseed=0,
            silent=True,
        )
    )
    if values.ndim == 3:
        values = values[0, :, 0]
    elif values.ndim == 2:
        values = values[0]
    else:
        values = values.reshape(-1)
    features = [
        {"text": token, "weight": value}
        for token, value in zip(tokens, values)
    ]
    return _feature_result(
        "SHAP local text attribution",
        assessment,
        features,
        (
            "SHAP estimates each text segment's contribution to this model's "
            "current qualitative assessment using sampled input perturbations. "
            "The classifier returns hard labels, not calibrated probabilities; "
            "these values are approximate model attributions, not independent "
            "evidence or proof of fraud."
        ),
    )
