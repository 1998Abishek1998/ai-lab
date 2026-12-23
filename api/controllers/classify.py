from api.core.config import UNSURE_BELOW
from api.schemas.classify import ClassifyBatchIn, ClassifyBatchOut, ClassifyIn, ClassifyOut
from api.services import classifier


def _result(probs) -> ClassifyOut:
    digit = int(probs.argmax())
    return ClassifyOut(
        digit=digit,
        probability=round(float(probs[digit]), 4),
        unsure=bool(probs[digit] < UNSURE_BELOW),
        probabilities=[round(float(p), 4) for p in probs],
    )


def classify_digit(body: ClassifyIn) -> ClassifyOut:
    return _result(classifier.predict_proba(body.pixels))


def classify_digits(body: ClassifyBatchIn) -> ClassifyBatchOut:
    return ClassifyBatchOut(results=[_result(p) for p in classifier.predict_proba_many(body.images)])
