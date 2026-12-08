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
    password = np.empty(160000000, dtype=np.uint8)
    password[:len(seed)] = list(map(ord, list(seed)))
    l = len(seed)
    i = 0
    while True:
        solvable_length = int(len(seed) + (i + 1 + 1) / 2 * (i + 1))
        print(solvable_length, i, l)
        if solvable_length > start + length - 1:
            break
        new_chunk = password[i : i + i + 1][::-1]
        try:
            password[l: l + len(new_chunk)] = new_chunk
        except ValueError:
            break
        l += len(new_chunk)
        i += 1
    # get the one or two chunks and reverse them
    password = "".join(map(chr, password[:l]))
    ti = -1/2+np.sqrt(2*(l-len(seed))+1/4)
    i0 = int(-1/2+np.sqrt(2*(start-len(seed))+1/4))
    i1 = i0 + 1
    c0 = password[i0: i0 + i0 + 1][::-1]
    c1 = password[i1: i1 + i1 + 1][::-1]
    tl = int(len(seed) + (1 + i1) / 2 * i1)
    tmp = c0 + c1
    idx = tl - len(tmp)
    return tmp[start - idx : start - idx + length]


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
puzzle.answer_b = answer
