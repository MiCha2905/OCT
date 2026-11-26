
# Name: Sanchit Luthra
# Roll no:- 102303486
# Approach: Sort campaigns by ending day and use binary search to find compatible campaigns.
# Apply dynamic programming to maximize total revenue by choosing whether to accept or skip each campaign.
# Complexity: O(N log N) time, O(N) space.

import sys
from bisect import bisect_right

def solve():
    input = sys.stdin.readline

    n, g = map(int, input().split())

    campaigns = []

    for _ in range(n):
        s, e, v = map(int, input().split())
        campaigns.append((e, s, v))

    
    campaigns.sort()

    ends = [campaign[0] for campaign in campaigns]

    
    dp = [0] * (n + 1)

    for i in range(n):
        e, s, v = campaigns[i]

   
        j = bisect_right(ends, s - g - 1, 0, i)

   
        dp[i + 1] = max(dp[i], v + dp[j])


    print(dp[n])


if __name__ == "__main__":
    solve()
