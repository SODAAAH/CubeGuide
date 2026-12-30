package com.cubeguide.app.vision.color

/**
 * Exact O(n^3) Hungarian / Jonker-Volgenant style linear assignment solver for square cost matrices.
 * Used to solve the global 48x48 balanced sticker-to-color assignment in <0.2 ms.
 */
object HungarianSolver {

    /**
     * Given an n x n cost matrix `cost[row][col]`, returns an array `assignment` of length `n`
     * where `assignment[row] = col` minimizes the total cost sum.
     */
    fun solve(cost: Array<DoubleArray>): IntArray {
        val n = cost.size
        if (n == 0) return IntArray(0)
        require(cost.all { it.size == n }) { "Cost matrix must be square" }

        // 1-indexed potentials u[0..n], v[0..n], matched row p[0..n], predecessor way[0..n]
        val u = DoubleArray(n + 1)
        val v = DoubleArray(n + 1)
        val p = IntArray(n + 1)
        val way = IntArray(n + 1)

        for (i in 1..n) {
            p[0] = i
            var j0 = 0
            val minv = DoubleArray(n + 1) { Double.POSITIVE_INFINITY }
            val used = BooleanArray(n + 1)
            do {
                used[j0] = true
                val i0 = p[j0]
                var delta = Double.POSITIVE_INFINITY
                var j1 = 0
                val rowCost = cost[i0 - 1]
                for (j in 1..n) {
                    if (!used[j]) {
                        val cur = rowCost[j - 1] - u[i0] - v[j]
                        if (cur < minv[j]) {
                            minv[j] = cur
                            way[j] = j0
                        }
                        if (minv[j] < delta) {
                            delta = minv[j]
                            j1 = j
                        }
                    }
                }
                for (j in 0..n) {
                    if (used[j]) {
                        u[p[j]] += delta
                        v[j] -= delta
                    } else {
                        minv[j] -= delta
                    }
                }
                j0 = j1
            } while (p[j0] != 0)

            do {
                val j1 = way[j0]
                p[j0] = p[j1]
                j0 = j1
            } while (j0 != 0)
        }

        val result = IntArray(n)
        for (j in 1..n) {
            result[p[j] - 1] = j - 1
        }
        return result
    }
}
