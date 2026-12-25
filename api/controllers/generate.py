from api.schemas.generate import GenerateIn, GenerateOut
from api.services import generate


def generate_text(body: GenerateIn) -> GenerateOut:
    return GenerateOut(prompt=body.prompt,
                       text=generate.generate(body.prompt, body.length, body.temperature, body.seed))
