from api.core.config import UNSURE_BELOW
from api.schemas.classify import ClassifyIn, ClassifyOut
from api.services import classifier


def classify_digit(body: ClassifyIn) -> ClassifyOut:
    probs = classifier.predict_proba(body.pixels)
    digit = int(probs.argmax())
    return ClassifyOut(
        digit=digit,
        probability=round(float(probs[digit]), 4),
        unsure=bool(probs[digit] < UNSURE_BELOW),
        probabilities=[round(float(p), 4) for p in probs],
    )
