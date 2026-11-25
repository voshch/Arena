import sys

import coverage

if len(sys.argv) < 3:
    sys.exit("usage: scope-coverage.py <data file> <scoped data file> [context regex]...\n  writes the lines and arcs the data file recorded in contexts matching any regex into a context-free data file, all of them without a regex")
data = coverage.CoverageData(sys.argv[1])
data.read()
data.set_query_contexts(sys.argv[3:] or None)
scoped = coverage.CoverageData(sys.argv[2])
scoped.add_arcs({path: data.arcs(path) or [] for path in data.measured_files()})
scoped.write()
