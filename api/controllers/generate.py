from fastapi import HTTPException

from api.schemas.generate import GenerateIn, GenerateOut
from api.services import generate


def generate_text(body: GenerateIn) -> GenerateOut:
    bad = generate.unknown(body.prompt)
    if bad:
        # same shape as every other 422; names at most 10 of the characters, never the whole prompt
        raise HTTPException(422, [{"loc": ["body", "prompt"],
                                   "msg": f"characters not in the training text: {bad[:10]}"}])
    return GenerateOut(prompt=body.prompt,
                       text=generate.generate(body.prompt, body.length, body.temperature, body.seed))
