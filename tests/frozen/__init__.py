"""The two simulators as they stood before the single simulation core (commit a628615), kept whole and never edited.

They are the yardstick: `test_core_matches_frozen.py` runs the same strategies through these and through the engine
and requires the same record, to the last digit. Only the import lines that tie the files to each other were
changed, and one comment that pointed outside this repository. Everything they import from the package (the graph, the operators, the figures) is the live code.
"""
