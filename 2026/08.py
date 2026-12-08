from aocd.models import Puzzle

YEAR = 2026
DAY = 8

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
def a(data, extra=0):
    seed, start, length = [line.split(" ")[-1] for line in data.splitlines()]
    start = int(start) + extra
    length = int(length)
    password = seed
    i = 0
    prev_chunk = ""
    prevprev_chunk = ""
    l = len(password)
    while True:
        if i > start:
            break
        new_chunk = password[:i + 1][::-1]
        l += len(new_chunk)
        password = (password + new_chunk)[1:100000000]
        if l > start + length - 1:
            break
        prevprev_chunk, prev_chunk = prev_chunk, new_chunk
        i += 1
    tmp = prev_chunk + new_chunk
    idx = l - 1 - len(tmp) + 2
    return  tmp[start - idx : start - idx + length]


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
        print(f"Example answer: {example_answer} (expecting: {example.answer_b})")
        assert str(example_answer) == example.answer_b
answer = b(puzzle.input_data)
print("b:", answer)
puzzle.answer_b = answer
