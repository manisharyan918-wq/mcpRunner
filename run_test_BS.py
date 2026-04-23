import asyncio
import os
import argparse
import json
import re
from datetime import datetime
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from mcp_use import MCPAgent, MCPClient

# -----------------------
# Parser for test file
# -----------------------
def parse_test_file(path: str):
    test_cases = []
    current = {"summary": None, "steps": []}

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.rstrip("\n")
            line = raw.strip()
            if not line:
                continue

            if line.lower().startswith("test case:"):
                if current["summary"] or current["steps"]:
                    test_cases.append(current)
                current = {
                    "summary": raw[len("Test Case:"):].strip() if raw.lower().startswith("test case:") else raw,
                    "steps": []
                }
            else:
                current["steps"].append(raw)

    if current["summary"] or current["steps"]:
        test_cases.append(current)

    return test_cases

# -----------------------
# Helpers to extract JSON
# -----------------------
def extract_json(raw: str):
    """
    Extract valid JSON payload from raw LLM output by removing markdown/code fences
    and trimming surrounding text when possible.
    """
    if not raw:
        return raw

    # common pattern: ```json { ... } ```
    m = re.search(r"```json\s*(\{.*\})\s*```", raw, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1)

    # any code fence block
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1)

    # sometimes LLM prints JSON inline with surrounding text - try to find first { ... } block
    m = re.search(r"(\{.*\})", raw, re.DOTALL)
    if m:
        return m.group(1)

    # fallback: return raw (likely not valid JSON)
    return raw

# -----------------------
# HTML report generator
# -----------------------
def generate_html_report(results, output_file="report.html"):
    total = len(results)
    passed = sum(1 for r in results if r["overall_status"] == "PASS")
    failed = sum(1 for r in results if r["overall_status"] == "FAIL")
    unknown = total - passed - failed

    testcase_blocks = ""
    for i, r in enumerate(results, start=1):
        steps_html = ""
        for s in r["steps"]:
            status_class = (
                "pass" if s["status"] == "PASS"
                else "fail" if s["status"] == "FAIL"
                else "unknown"
            )
            steps_html += f"""
                <li>
                  <span class="{status_class}">{s['status']}</span> – {s['step']}
                  <div style="margin-left:20px; font-size:smaller; color:#555;">
                    {s['details']}
                  </div>
                </li>
            """

        testcase_blocks += f"""
        <div class="testcase">
          <h3>{i}. {r["summary"]} – 
            <span class="{r['overall_status'].lower()}">{r['overall_status']}</span>
          </h3>
          <button onclick="toggleSteps('steps{i}')">Show/Hide Steps</button>
          <ul id="steps{i}" class="steps">{steps_html}</ul>
        </div>
        """

    html_content = f"""
    <html>
    <head>
      <title>Test Report</title>
      <style>
        body {{ font-family: Arial, sans-serif; background:#fafafa; padding:20px; }}
        h1 {{ color:#333; }}
        .summary {{ margin-bottom:20px; padding:10px; background:#eee; border-radius:8px; }}
        .testcase {{ margin:10px 0; padding:10px; border:1px solid #ccc; border-radius:8px; }}
        .pass {{ color:green; font-weight:bold; }}
        .fail {{ color:red; font-weight:bold; }}
        .unknown {{ color:orange; font-weight:bold; }}
        .steps {{ margin-left:20px; display:none; }}
        button {{ margin-top:5px; }}
      </style>
    </head>
    <body>
      <h1>📊 Test Execution Report</h1>
      <div class="summary">
        <p>Total Test Cases: {total}</p>
        <p>✅ Passed: {passed}</p>
        <p>❌ Failed: {failed}</p>
        <p>⚠️ Unknown: {unknown}</p>
      </div>

      {testcase_blocks}

      <script>
      function toggleSteps(id) {{
        var el = document.getElementById(id);
        if (el.style.display === "none") {{
          el.style.display = "block";
        }} else {{
          el.style.display = "none";
        }}
      }}
      </script>
    </body>
    </html>
    """

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"✅ HTML report saved to {output_file}")


def escape_html(s):
    if s is None:
        return ""
    return (str(s)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
            .replace("'", "&#039;"))

# -----------------------
# Main runner
# -----------------------
async def main(test_file: str, use_browserstack: bool = False):
    load_dotenv()

    test_cases = parse_test_file(test_file)
    if not test_cases:
        print("No test cases found in file.")
        return

    playwright_config = {
        "command": "npx",
        "args": ["-y", "@playwright/mcp@latest"]
    }

    browserstack_config = {
        "command": "npx",
        "args": ["-y", "@browserstack/mcp-server@latest"],
        "env": {
            "BROWSERSTACK_USERNAME": os.getenv("BROWSERSTACK_USERNAME", ""),
            "BROWSERSTACK_ACCESS_KEY": os.getenv("BROWSERSTACK_ACCESS_KEY", "")
        }
    }

    config = {"mcpServers": {"playwright": playwright_config}}
    if use_browserstack:
        config["mcpServers"]["browserstack"] = browserstack_config

    client = MCPClient.from_dict(config)
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    agent = MCPAgent(llm=llm, client=client, max_steps=50)

    all_results = []

    for case in test_cases:
        summary = case["summary"] or "Unnamed Test"
        steps = case["steps"]

        print(f"\n🚀 Running Test Case: {summary}")

        prompt = f"""
You are a test executor. Run the following test case step by step using Playwright.

Summary: {summary}
Steps:
{chr(10).join(steps)}

Instructions:
- Execute steps in order.
- Stop execution if a step fails.
- Return results strictly in JSON and nothing else. Do not include any explanation or Markdown code fences.
Use this exact JSON schema:
{{
  "summary": "{summary}",
  "steps": [
    {{"step": "Step text", "status": "PASS/FAIL/UNKNOWN", "details": "Describe what happened"}}
  ],
  "overall_status": "PASS/FAIL/UNKNOWN"
}}
"""
        raw_result = await agent.run(prompt)

        # try to extract JSON
        cleaned = extract_json(raw_result)

        try:
            parsed = json.loads(cleaned)
            # normalize statuses to known values
            if "summary" not in parsed:
                parsed["summary"] = summary
            if "steps" not in parsed:
                parsed["steps"] = [{"step": s, "status": "UNKNOWN", "details": ""} for s in steps]
            if "overall_status" not in parsed:
                # infer from steps
                statuses = [st.get("status", "UNKNOWN").upper() for st in parsed["steps"]]
                if "FAIL" in statuses:
                    parsed["overall_status"] = "FAIL"
                elif all(s == "PASS" for s in statuses):
                    parsed["overall_status"] = "PASS"
                else:
                    parsed["overall_status"] = "UNKNOWN"
            result = parsed
        except Exception as e:
            # fallback: mark steps as UNKNOWN and include raw output
            result = {
                "summary": summary,
                "steps": [{"step": s, "status": "UNKNOWN", "details": raw_result} for s in steps],
                "overall_status": "UNKNOWN"
            }

        all_results.append(result)

        # simple console printout
        print(f"\n### 📝 Report for: {summary}")
        for st in result["steps"]:
            icon = "✅" if (st.get("status","").upper()=="PASS") else ("❌" if st.get("status","").upper()=="FAIL" else "❓")
            print(f"- {icon} {st.get('step')} → {st.get('status')} ({st.get('details')})")
        print(f"\n**Overall Result: {result.get('overall_status')}**\n")

    # Save JSON report
    with open("test_report.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    # Generate HTML report
    html_path = generate_html_report(all_results, output_file="test_report.html")
    print(f"\nHTML report saved to: {html_path}")
    print("Open it in a browser to view the summary and details.")

# -----------------------
# CLI entrypoint
# -----------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--testfile", required=True, help="Path to the test steps file")
    parser.add_argument("--browserstack", action="store_true",
                        help="Use BrowserStack MCP server instead of Playwright MCP")
    args = parser.parse_args()

    asyncio.run(main(args.testfile, use_browserstack=args.browserstack))
