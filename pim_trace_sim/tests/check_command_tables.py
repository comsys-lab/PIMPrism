#!/usr/bin/env python3
"""List commands whose three tables disagree about which levels they name.

One such case: WRGB is declared as addressing the channel, but its action
scope is the rank and its preq lambda is registered at the rank level.  Cutting
the address at the addressing level therefore left get_preq_command descending
into a child that was not there.  This script checks the other thirty-six.

It is a record, not a test -- it prints a table and never fails.  Re-run it when
the command list changes; the PIM command count is expected to go from 17 to 24.

  usage: tests/check_command_tables.py [path/to/AiM_Unified.cpp]
"""
import re, sys

path = sys.argv[1] if len(sys.argv) > 1 else "src/AiMulator/src/dram/impl/AiM_Unified.cpp"
src = open(path).read()


def uncommented(text):
    return "\n".join(l for l in text.split("\n") if not l.strip().startswith("//"))


def impl_def(name):
    m = re.search(r"ImplDef %s = \{(.*?)\n    \};" % name, src, re.S)
    return re.findall(r'"([^"]+)"', uncommented(m.group(1)))


def lut(name):
    m = re.search(r"ImplLUT %s = LUT \(\s*\w+, \w+, \{(.*?)\n      \}\n    \);" % name, src, re.S)
    return dict(re.findall(r'\{"([^"]+)",\s*"([^"]+)"\}', uncommented(m.group(1))))


levels, commands = impl_def("m_levels"), impl_def("m_commands")
addressing, scope = lut("m_command_addressing_level"), lut("m_command_action_scope")
depth = {name: i for i, name in enumerate(levels)}

registered = {}
for table in ("m_preqs", "m_actions", "m_rowhits", "m_rowopens"):
    for level, command in re.findall(
            r'%s\[m_levels\["(\w+)"\]\]\[m_commands\["([^"]+)"\]\]' % table, src):
        registered.setdefault(command, {}).setdefault(table, set()).add(level)

print(f"{'command':14}{'addressing':12}{'action scope':14}{'preq at':14}{'action at':14}")
print("-" * 82)
disagreements = []
for command in commands:
    a, s = addressing.get(command), scope.get(command)
    at = lambda t: ",".join(sorted(registered.get(command, {}).get(t, set()),
                                   key=lambda x: depth[x])) or "-"
    notes = []
    if a is None:
        notes.append("no addressing level")
    if s is None:
        notes.append("no action scope")
    if a and s and depth[s] > depth[a]:
        notes.append(f"action scope ({s}) is deeper than the addressing level ({a})")
    for table, label in (("m_preqs", "preq"), ("m_actions", "action")):
        for level in registered.get(command, {}).get(table, set()):
            if a and depth[level] > depth[a]:
                notes.append(f"{label} registered at {level}, deeper than the addressing level")
    print(f"{command:14}{str(a):12}{str(s):14}{at('m_preqs'):14}{at('m_actions'):14}"
          f"{'; '.join(notes)}")
    if notes:
        disagreements.append((command, notes))

print()
print(f"{len(commands)} commands, {len(disagreements)} disagree")
for command, notes in disagreements:
    print(f"  {command}: {'; '.join(notes)}")
