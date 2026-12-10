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
                for x, c in enumerate(line[s_start : s_start + s_width]):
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


answer = a(puzzle.input_data)
print("a:", answer)
assert answer == 48467607552


def b_star(starts, goals, walls, lim_x, lim_y):
    def h(nodes):
        return int(
            sum(
                abs(goal.real - node.real) + abs(goal.imag - node.imag)
                for node, goal in zip(nodes, goals)
            )
        )

    open_set = queue.PriorityQueue()
    # (f_score, dummy, pos, dir)
    open_set.put((0, 0, starts, 1))

    g_score = defaultdict(lambda: 1 << 30)
    g_score[(frozenset(starts), 1)] = 0

    f_score = defaultdict(lambda: 1 << 30)
    f_score[(frozenset(starts), 1)] = h(starts)

    i = 1
    while not open_set.empty():
        _, _, curr_pos, curr_dir = open_set.get()
        if set(curr_pos) == set(goals):
            return int(g_score[(frozenset(curr_pos), curr_dir)])

        dirs = {1, -1j, -1, 1j}
        for dir in dirs:
            next_nodes = []
            proceed = False
            for pos in curr_pos:
                next_node = pos + dir
                if next_node in walls:
                    next_node = pos
                else:
                    proceed = True
                next_nodes.append(next_node)
            if not proceed:
                continue
            tentative_g_score = g_score[(frozenset(curr_pos), curr_dir)] + 1
            if tentative_g_score < g_score[(frozenset(next_nodes), dir)]:
                g_score[(frozenset(next_nodes), dir)] = tentative_g_score
                f_score[(frozenset(next_nodes), dir)] = tentative_g_score + h(
                    next_nodes
                )
                open_set.put(
                    (
                        f_score[(frozenset(next_nodes), dir)],
                        i,
                        next_nodes,
                        dir,
                    )
                )
                i += 1


# Part b
def b(data):
    out = 1
    regions = data.split("\n\n")
    for region in regions:
        nbr_sections = region.count("@")
        crystals = set()
        robots = []
        shelters = []
        for y, line in enumerate(region.split("\n")):
            for x, c in enumerate(line):
                coord = x + y * 1j
                match c:
                    case "@":
                        robots.append(coord)
                    case "S":
                        shelters.append(coord)
                    case "#":
                        crystals.add(coord)
        width = len(line)
        height = y + 1
        nbr_sections = len(robots)
        # Max number of times it can make sense to push the same
        # button in a row:
        lim_x = (width - (nbr_sections + 1)) // nbr_sections - 1
        lim_y = height - 2 - 1
        res = b_star(robots, shelters, crystals, lim_x, lim_y)
        print(res)
        out *= res
    return out


for example in puzzle.examples:
    if example.answer_b:
        example_answer = b(example.input_data)
        print(f"Example answer: {example_answer} (expecting: {example.answer_b})")
        assert str(example_answer) == 21 * 16 * 34
answer = b(puzzle.input_data)
print("b:", answer)
puzzle.answer_b = answer
