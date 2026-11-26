
# Name: Sanchit Luthra
# Roll no:- 102303486
# Approach: Iterative graph traversal with cycle detection and memoization.
# Complexity: O(N + Q) time, O(N) space.

import sys

def solve():
    input = sys.stdin.readline

    n, q = map(int, input().split())

    r = [0] + list(map(int, input().split()))
    queries = list(map(int, input().split()))

    # 0 = Unvisited, 1 = Visiting, 2 = Processed
    state = [0] * (n + 1)
    landing = [0] * (n + 1)
    dist = [0] * (n + 1)

    # Preprocess all links
    for start in range(1, n + 1):

        if state[start] != 0:
            continue

        path = []
        cur = start

        while cur != 0 and state[cur] == 0:

           
            if r[cur] == 0:
                state[cur] = 2
                landing[cur] = cur
                dist[cur] = 0
                break

            state[cur] = 1
            path.append(cur)
            cur = r[cur]

        
        if cur != 0 and state[cur] == 1:

            for node in path:
                landing[node] = -1
                state[node] = 2

        
        else:

            for node in reversed(path):

                if landing[cur] == -1:
                    landing[node] = -1

                else:
                    landing[node] = landing[cur]
                    dist[node] = dist[cur] + 1

                state[node] = 2
                cur = node

    
    ans = []

    for x in queries:
        if landing[x] == -1:
            ans.append("LOOP")
        else:
            ans.append(f"{landing[x]} {dist[x]}")

    sys.stdout.write("\n".join(ans))


if __name__ == "__main__":
    solve()
