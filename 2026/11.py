from aocd.models import Puzzle

YEAR = 2026
DAY = 11

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
def a(data):
    acc = 2026
    for line in data.splitlines():
        if "if" in line:
            line += " else acc"
        acc = eval(line.split("=")[1])
    return acc


example_answer = a(puzzle.examples[0].input_data)
print(f"Example answer: {example_answer} (expecting: {3545})")
assert example_answer == 3545
answer = a(puzzle.input_data)
print("a:", answer)
puzzle.answer_a = answer


# Part b
def b(data):
    tmp = [2026]
    for line in data.splitlines()[::-1]:
        if not "if" in line:
            if "acc +" in line:
                n = int(line.split("acc +")[-1])
            elif "- acc" in line:
                n = int(line.split("- acc")[0].split("=")[1])
            else:
                print("!!!")
            tmp = [t - n for t in tmp]
        else:
            breakpoint()
    return len(set(tmp))


example_answer = b(puzzle.examples[0].input_data)
print(f"Example answer: {example_answer} (expecting: 40)")
assert example_answer == 40
answer = b(puzzle.input_data)
print("b:", answer)
puzzle.answer_b = answer
