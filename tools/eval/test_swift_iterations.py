import unittest
from grade_swift_iterations import inspect_stage, probe, followups, request_examples, candidate
from swift_iterations import TRAIN, AUDIT
from swift_studio_grade import fingerprint


class IterationTests(unittest.TestCase):
    def test_request_boundaries(self):
        history = [dict(role=r) for r in ("system","user","assistant","user","assistant","tool","assistant","user","assistant")]
        row = dict(task_id="test",messages=history,requests=3,complete=True,stages=[dict(selection="clean")]*3)
        a,b = request_examples(row)
        self.assertEqual(len(a["stages"]),2)
        self.assertEqual(len(a["messages"]),7)
        self.assertFalse(a["complete"])
        self.assertEqual([m.get("train",True) for m in b["messages"] if m["role"]=="assistant"],[False,False,False,True])
        self.assertEqual([m.get("train",True) for m in a["messages"] if m["role"]=="assistant"],[False,True,True])

    def test_compiler_repair_as_context(self):
        clean = dict(selection="clean")
        repaired = dict(selection="build_review",compiler_recovery=True)
        stages = [clean,repaired,clean,dict(selection="unsolved"),clean]
        self.assertEqual(candidate(stages),(1,0,3))
        messages = [dict(role=r) for r in ["user","assistant"]*3]
        self.assertEqual([m.get("train",True) for m in followups(messages,stages) if m["role"]=="assistant"],[False,False,True])
        row = dict(task_id="test",messages=messages,requests=3,complete=True,stages=stages[:3])
        self.assertEqual([r["requests"] for r in request_examples(row)],[3])

    def test_followup_loss(self):
        history = [dict(role=r) for r in ("system","user","assistant","tool","assistant","user","assistant")]
        result = followups(history)
        self.assertEqual([m.get("train",True) for m in result if m["role"]=="assistant"],[False,False,True])
        self.assertTrue(all("train" not in m for m in history))

    def test_no_future_context_or_reset(self):
        prompts = TRAIN["Draft"]
        previous = [dict(role="user",content=prompts[0]),dict(role="assistant",content="Done")]
        for messages in ([dict(role="user",content=prompts[1])],
                         previous+[dict(role="user",content=p) for p in prompts[1:]]):
            with self.assertRaises(ValueError):
                inspect_stage("Draft",2,dict(full_messages=messages,prompt=prompts[1]),previous,{},None,prompts)

    def test_old_features_still_required(self):
        code = 'import SwiftUI\n@main struct A: App { var body: some Scene { WindowGroup { Text("Demo") } } }'
        missing = probe("Draft",4,{"A.swift":code})
        self.assertIn("TextEditor",missing)
        self.assertIn("Stepper",missing)
        self.assertIn("Toggle",missing)
        self.assertTrue(set(TRAIN).isdisjoint(AUDIT))

    def test_local_tool_links_and_last_build(self):
        prompts = TRAIN["Draft"]
        previous = [dict(role="user",content=prompts[0]),dict(role="assistant",content="Done")]
        files = {"A.swift":'import SwiftUI @main WindowGroup TextEditor @AppStorage("draft") "Clear" wordCount .alert( .destructive .cancel .disabled('}
        call = dict(id="b",function=dict(name="build_swift",arguments="{}"))
        result = dict(tool_call_id="b",name="build_swift",code="{}",stdout="",value="Build succeeded sha256="+fingerprint(files))
        messages = previous+[dict(role="user",content=prompts[1]),dict(role="assistant",tool_calls=[call]),
                             dict(role="tool",tool_call_id="b",name="build_swift",content=result["value"]),
                             dict(role="assistant",content="Built")]
        t = dict(task_id="Draft",prompt=prompts[1],full_messages=messages,
                 summary=dict(exit_reason="completed",tool_errors_count=0,total_completion_tokens=30,peak_context_tokens=200),
                 turns=[dict(finish_reason="tool_calls",tool_results=[result])],
                 tool_schema_json='[{"function":{"name":"build_swift"}},{"function":{"name":"eval_python"}},{"function":{"name":"read_file"}}]')
        def grade(old=None):
            return inspect_stage("Draft",2,t,previous,files,old,prompts)["selection"]
        self.assertEqual(grade(),"clean")
        self.assertEqual(grade(fingerprint(files)),"unsolved")
        files["A.swift"]+=" "
        self.assertEqual(grade(),"unsolved")
