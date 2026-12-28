"""ORCA-style input grammar shared by Baboon, Caesar and Hanuman.

    ! KEYWORDS          one or more lines
    %block
        Option value    # comment
    end
    %pal nprocs 8 end   one option on one line

Each program supplies its own blocks: {block: {"OptionName": (key, kind)}}.
Keywords, block names and option names ignore case; option names also ignore "_".
"""
import difflib
import math
import re
import shlex

from .messages import Problem


def keyword_style(text):
    """True when the first line that is not blank or a comment starts with !"""
    return next((line.lstrip().startswith("!") for line in text.splitlines()
                 if line.strip() and not line.lstrip().startswith("#")), False)


def tokens(line):
    # shlex would cut data/C#1 to data/C without a word.
    bare = re.sub(r"\"[^\"]*\"|'[^']*'", lambda m: "q"*len(m[0]), line)
    inside = re.match(r"[^#]*[^\s#]#[^\s#]", bare)
    if inside:
        raise ValueError("A # inside a word starts a comment. Put a path with # in quotes, or a space before the comment")
    lexer = shlex.shlex(line, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = "#"
    lexer.escape = ""  # Keep Windows paths literally, including inside double quotes.
    return list(lexer)


def normal(name):
    return name.lower().replace("_", "")


def hint(word, choices):
    close = difflib.get_close_matches(word, list(choices), n=1)
    return f". Did you mean {close[0]}?" if close else ""


def unknown(message, word, choices, what, example=lambda name: ""):
    """A misspelt name: the nearest valid one, the valid ones and the line to write."""
    close = difflib.get_close_matches(word, list(choices), n=1)
    suggestions = [f"Write {close[0]} instead of {word}."] if close else []
    return Problem(message, "A spelling mistake, or an option that belongs to another block.",
                   suggestions+[f"{what}: {', '.join(choices)}"], example(close[0]) if close else "")


def convert(key, kind, args):
    """Turn the words after an option into one value."""
    if kind not in (str, int, float, bool):
        return kind(args)
    if len(args) != 1:
        raise ValueError("Expected one value; quote file paths containing spaces")
    if kind is bool:
        if args[0].lower() not in ("true", "false"):
            raise ValueError("Expected true or false")
        return args[0].lower() == "true"
    result = kind(args[0])
    if kind is float and not math.isfinite(result):
        raise ValueError(f"Expected a normal number, not {args[0]}")
    return result


def parse(text, blocks, value=convert):
    """Return (keywords, {block: {key: value}}). Errors name the input line."""
    header, result, current = [], {}, None
    lookup = {block.lower(): {normal(n): spec for n, spec in options.items()}
              for block, options in blocks.items()}
    names = {block.lower(): list(options) for block, options in blocks.items()}

    def open_block(name):
        if name in result:
            raise Problem(f"Unknown or repeated block %{name}", "The block is written twice.",
                          [f"Put all options of %{name} into one %{name} ... end."])
        if name not in lookup:
            raise unknown(f"Unknown or repeated block %{name}{hint(name, lookup)}", name, lookup, "Blocks",
                          lambda close: f"%{close}\nend")
        result[name] = {}

    def option(block, words):
        spec = lookup[block].get(normal(words[0]))
        if spec is None:
            raise unknown(f"Unknown option {words[0]} in %{block}{hint(words[0], names[block])}", words[0],
                          names[block], f"Options of %{block}",
                          lambda close: f"%{block}\n    {' '.join([close, *(quote(w) if ' ' in w else w for w in words[1:])])}\nend")
        key, kind = spec
        if key in result[block]:
            raise ValueError(f"Repeated option {words[0]}")
        args = words[1:]
        if args and args[0] == "=":
            args = args[1:]
        try:
            result[block][key] = value(key, kind, args)
        except ValueError as error:
            if words[0] in str(error).split():
                raise
            raise ValueError(f"{words[0]}: {error}") from error

    for number, line in enumerate(text.splitlines(), 1):
        try:
            stripped = line.lstrip()
            if stripped.startswith("!"):
                if current is not None:
                    raise ValueError("Close the previous block with end")
                header.extend(tokens(stripped[1:]))
                continue
            words = tokens(line)
            if not words:
                continue
            if not header:
                raise ValueError("First non-comment line must start with !")
            first = words[0].lower()
            if first.startswith("%"):
                if current is not None:
                    raise ValueError("Close the previous block with end")
                if len(words) == 1:
                    current = first[1:]
                    open_block(current)
                elif len(words) > 2 and words[-1].lower() == "end":
                    open_block(first[1:])
                    option(first[1:], words[1:-1])
                else:
                    raise ValueError("Write %block on its own line, or %block Option value end")
            elif first == "end":
                if current is None or len(words) != 1:
                    raise ValueError("Unexpected end")
                current = None
            elif current is None:
                raise ValueError("Options belong inside a %block ... end")
            else:
                option(current, words)
        except ValueError as error:
            raise ValueError(f"Input line {number}: {error}") from error
    if current is not None:
        raise ValueError(f"Missing end for %{current}")
    if not header:
        raise ValueError("Missing ! calculation keywords")
    return header, result


def quote(value):
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, str):
        delimiter = '"' if '"' not in value else "'"
        if delimiter in value or "\n" in value or "\r" in value:
            raise ValueError("Value cannot be represented in keyword input")
        return delimiter + value + delimiter
    if isinstance(value, (tuple, list)):
        return " ".join(map(quote, value))
    return str(value)
