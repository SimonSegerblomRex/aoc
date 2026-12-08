from math import sqrt

from aocd.models import Puzzle

YEAR = 2026
DAY = 8

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
def a(data, extra=0):
    seed, start, length = [line.split(" ")[-1] for line in data.splitlines()]
    start = int(start) + extra
    length = int(length)
    # The length of the string after iteration i is
    #
    #   l = len(seed) + (i + 1) / 2 * i
    #
    # We can calucalte the number of iterations needed:
    #
    #   i_last = -1/2 + sqrt(2*(l - len(seed)) + 1/4))
    #
    # But we don't actually need to run these many iterations.
    # i_last will use i_last charcteras starting as position i_last,
    # so we only need to run
    #
    #   i_needed = -1/2 + sqrt(2*(i_last + i_last) + 1/4))
    #
    # iterations and then just flip the last chunk.
    last_c_i = int(-1 / 2 + sqrt(2 * (start - len(seed)) + 1 / 4)) + 1
    last_p_i = int(-1 / 2 + sqrt(2 * (last_c_i + last_c_i) + 1 / 4)) + 1
    buf_size = int(len(seed) + (last_p_i + 1) / 2 * last_p_i)
    password = bytearray(buf_size)
    password[: len(seed)] = list(map(ord, list(seed)))
    p_length = len(seed)
    c_length = 1
    while p_length < buf_size:
        new_chunk = password[c_length - 1 : c_length - 1 + c_length][::-1]
        password[p_length : p_length + c_length] = new_chunk
        p_length += c_length
        c_length += 1
    last_chunk = password[last_c_i : last_c_i + last_c_i + 1][::-1]
    generated_length = int(len(seed) + (last_c_i + 1) / 2 * last_c_i)
    idx = generated_length - len(last_chunk)
    return "".join(map(chr, last_chunk[start - idx : start - idx + length]))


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
