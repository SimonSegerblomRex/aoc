import queue
from collections import defaultdict

from aocd.models import Puzzle

YEAR = 2026
DAY = 10

puzzle = Puzzle(year=YEAR, day=DAY)


def a_star(start, goal, walls):
    def h(node):
        return int(abs(goal.real - node.real) + abs(goal.imag - node.imag))

    open_set = queue.PriorityQueue()
    # (f_score, dummy, pos, dir)
    open_set.put((0, 0, start, 1))

    g_score = defaultdict(lambda: 1 << 30)
    g_score[(start, 1)] = 0

    f_score = defaultdict(lambda: 1 << 30)
    f_score[(start, 1)] = h(start)

    i = 1
    while not open_set.empty():
        _, _, curr_pos, curr_dir = open_set.get()
        if curr_pos == goal:
            return int(g_score[(curr_pos, curr_dir)])

        dirs = {1, -1j, -1, 1j}
        for dir in dirs:
            next_node = curr_pos + dir
            if next_node in walls:
                continue
            tentative_g_score = g_score[(curr_pos, curr_dir)] + 1
            if tentative_g_score < g_score[(next_node, dir)]:
                g_score[(next_node, dir)] = tentative_g_score
                f_score[(next_node, dir)] = tentative_g_score + h(next_node)
                open_set.put(
                    (
                        f_score[(next_node, dir)],
                        i,
                        next_node,
                        dir,
                    )
                )
                i += 1


# Part a
def a(data):
    out = 1
    regions = data.split("\n\n")
    for region in regions:
        nbr_sections = region.count("@")
        lines = region.split("\n")
        s_width = (len(lines[0]) + nbr_sections - 1) // nbr_sections
        s_height = len(lines)
        sections = []
        s = 0
        for s_nbr in range(nbr_sections):
            s_start = s_nbr * s_width - s_nbr
            crystals = set()
            for y, line in enumerate(lines):
                for x, c in enumerate(line[s_start:s_start+s_width]):
                    coord = x + y * 1j
                    match c:
                        case "@":
                            start = coord
                        case "S":
                            goal = coord
                        case "#":
                            crystals.add(coord)
            res = a_star(start, goal, crystals)
            s += res
        out *= s
    return out


for example in puzzle.examples:
    if example.answer_a:
        example_answer = a(example.input_data)
        print(f"Example answer: {example_answer} (expecting: {example.answer_a})")
        assert str(example_answer) == example.answer_a
answer = a(puzzle.input_data)
print("a:", answer)
puzzle.answer_a = answer


# Part b
def b(data):
    print(data)
    breakpoint()


for example in puzzle.examples:
    if example.answer_b:
        example_answer = b(example.input_data)
        print(f"Example answer: {example_answer} (expecting: {example.answer_b})")
        assert str(example_answer) == example.answer_b
answer = b(puzzle.input_data)
print("b:", answer)
puzzle.answer_b = answer
