"""New semantic code comparison boundaries; no SDK or prior suite."""
import json
from pathlib import Path
import types
import unittest

from household_state_bench.exercise_attachment_v2 import compare_code_objects, code_semantics


FILENAME = str(Path(__file__).resolve())


def function(source):
    module = compile(source, FILENAME, 'exec', dont_inherit=True, optimize=0)
    return next(value for value in module.co_consts if type(value) is types.CodeType)


class ManagerCodeSemantics(unittest.TestCase):
    def test_equivalent_independent_code_objects_include_complete_content(self):
        source = 'def outer(x):\n def inner(y): return x+y+1\n return inner\n'
        comparison = compare_code_objects(function(source), function(source))
        self.assertTrue(comparison['equivalent'])
        self.assertEqual(comparison['differences'], {})
        self.assertTrue(comparison['marshal_bytes_are_diagnostic_only'])
        self.assertIn('co_consts', comparison['actual'])
        self.assertIn('co_flags', comparison['actual'])
        self.assertIn('co_freevars', comparison['actual'])
        json.dumps(comparison, allow_nan=False)

    def test_same_bytecode_different_constant_is_rejected(self):
        a, b = function('def f(x): return x+1\n'), function('def f(x): return x+2\n')
        self.assertEqual(a.co_code, b.co_code)
        result = compare_code_objects(a, b)
        self.assertFalse(result['equivalent'])
        self.assertIn('co_consts', result['differences'])

    def test_flags_names_and_line_metadata_are_not_discarded(self):
        a = function('def f(x): return global_value+x\n')
        # CO_NOFREE (0x40) is derived/normalized by CodeType.replace on
        # Python <=3.10, so it cannot establish a real flag mutation there.
        # Toggle CO_OPTIMIZED on this unexecuted fixture instead.
        changed = a.replace(co_flags=a.co_flags ^ 0x01, co_names=('other_global',),
                            co_firstlineno=a.co_firstlineno+1)
        self.assertNotEqual(a.co_flags,changed.co_flags)
        result = compare_code_objects(a, changed)
        self.assertFalse(result['equivalent'])
        self.assertTrue({'co_flags','co_names','co_firstlineno'} <= set(result['differences']))
        fields = code_semantics(a)
        self.assertTrue({'co_argcount','co_kwonlyargcount','co_nlocals','co_stacksize',
                         'co_code','co_consts','co_varnames','co_freevars','co_cellvars',
                         'co_filename','co_name','co_firstlineno'} <= set(fields))


if __name__ == '__main__':
    unittest.main()
