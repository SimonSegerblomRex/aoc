import numpy as np

from aocd.models import Puzzle

YEAR = 2026
DAY = 8

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
def a(data, extra=0):
    seed, start, length = [line.split(" ")[-1] for line in data.splitlines()]
    start = int(start) + extra
    length = int(length)
    # The length of the password after iteration i is
    #
    #   l = len(seed) + (i + 1) / 2 * i
    #
    # The required password length is
    #
    #   start + length
    #
    # but only need to generate the password so that we have
    #
    #   last_i + last_i + 1
    #
    # characters.
    last_i = int(-1 / 2 + np.sqrt(2 * (start - len(seed)) + 1 / 4)) + 1
    buf_size = last_i + last_i + 1
    password = np.empty(buf_size, dtype=np.uint8)
    password[: len(seed)] = list(map(ord, list(seed)))
    l = len(seed)
    i = 0
    while l < buf_size:
        new_chunk = password[i : i + i + 1][::-1]
        ld = len(new_chunk)
        if l + ld > buf_size:
            new_chunk = new_chunk[:buf_size - l]
        password[l : l + ld] = new_chunk
        l += ld
        i += 1
    # The two last chunks...
    i0 = last_i - 1
    i1 = last_i
    c0 = password[i0 : i0 + i0 + 1][::-1]
    c1 = password[i1 : i1 + i1 + 1][::-1]
    generated_length = int(len(seed) + (1 + i1) / 2 * i1)
    last_chunk = np.concatenate((c0, c1))
    idx = generated_length - len(last_chunk)
    last_chunk = "".join(map(chr, last_chunk))
    return last_chunk[start - idx : start - idx + length]


for example in puzzle.examples:
    if example.answer_a:
        example_answer = a(example.input_data)
        print(f"Example answer: {example_answer} (expecting: {example.answer_a})")
        assert str(example_answer) == example.answer_a
answer = a(puzzle.input_data)
print("a:", answer)
assert answer == "sdpbwhcbpghcssbw"


# Part b
def b(data):
    return a(data, extra=100000000000000)


for example in puzzle.examples:
    if example.answer_b:
        example_answer = b(example.input_data)
        print(f"Example answer: {example_answer} (expecting: edebcaac)")
        assert str(example_answer) == "edebcaac"
answer = b(puzzle.input_data)
print("b:", answer)
assert answer == "dppcsdpghwbsdpgc"
