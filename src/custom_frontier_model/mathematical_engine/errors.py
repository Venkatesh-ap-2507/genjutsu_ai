"""Input errors raised by the maths engine. Messages are written for an LLM
caller: they say what was wrong and what shape was expected."""


class MathInputError(ValueError):
    pass
