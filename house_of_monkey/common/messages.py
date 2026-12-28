"""An error that also says why it happened and what to try.

    raise Problem("No shape found", cause="...", suggestions=["..."], example="%block\n    Option 1\nend")

str(problem) is the message alone, so tables, 'reason' columns, code that reads the text and
'except ValueError' behave as before. Only the top-level handler prints the rest
(house_of_monkey/common/report.py).
"""


def advise(error, cause="", suggestions=(), example=""):
    """The same advice on an error whose class must stay, such as OSError or RuntimeError."""
    error.cause, error.suggestions, error.example = cause, list(suggestions), example
    return error


class Problem(ValueError):
    def __init__(self, message, cause="", suggestions=(), example=""):
        super().__init__(message)
        self.message, self.cause = message, cause
        self.suggestions, self.example = list(suggestions), example

    def __reduce__(self):     # errors come back from worker processes
        return type(self), (self.message, self.cause, self.suggestions, self.example)
