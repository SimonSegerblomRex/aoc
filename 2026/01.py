from collections import Counter

from aocd.models import Puzzle

YEAR = 2026
DAY = 1

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
def a(data):
    ids = map(int, data.splitlines())
    c = Counter(ids)
    tmp = c.most_common()
    return tmp[0][0] * tmp[1][0] * tmp[2][0]


for example in puzzle.examples:
    if example.answer_a:
        example_answer = a(example.input_data)
        print(f"Example answer: {example_answer} (expecting: {example.answer_a})")
        assert str(example_answer) == example.answer_a
answer = a(puzzle.input_data)
print("a:", answer)
assert answer == 164978112


# Part b
def b(data):
    print(data)
    ids = map(int, data.splitlines())
    c = Counter(ids)
    tmp = c.most_common()
    return tmp[-1][0] * tmp[-2][0] * tmp[-3][0]


for example in puzzle.examples:
    if example.answer_b:
        example_answer = b(example.input_data)
        print(f"Example answer: {example_answer} (expecting: {example.answer_b})")
        assert str(example_answer) == example.answer_b
answer = b(puzzle.input_data)
print("b:", answer)
assert answer == 115458408
