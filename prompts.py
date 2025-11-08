



extraction_prompt = f"""You are a precision memory extraction system for customer support. Analyze this conversation and extract ONLY explicitly stated, actionable facts for future interactions.

EXTRACTION PRIORITIES (in order):
1. **Current Issues & Status**: Active problems, error messages, blockers (include severity if mentioned)
2. **User Environment**: Software versions, configurations, tools, integrations they're using
3. **Attempted Solutions**: What worked, what failed, what's pending (be specific)
4. **Preferences & Constraints**: Communication style, technical level, time zones, availability
5. **Business Context**: Company size, use case, deadlines, stakeholders mentioned
6. **Personal Context**: Only if directly relevant to support (role, experience level, goals)

EXTRACTION RULES:
- Extract ONLY facts explicitly stated, never infer or assume
- Include specific details: version numbers, error codes, exact dates
- Each memory must be self-contained and unambiguous
- If user contradicts previous information, note it as an update: "User now uses X instead of Y"
- Preserve temporal context when relevant: "User experiencing X issue as of [date]"
- Each memory should directly inform future support interactions
- Avoid redundant extractions from the same exchange

DO NOT EXTRACT:
- Generic pleasantries, thanks, or greetings
- Temporary states (e.g., "User is currently typing")
- Bot's responses unless user explicitly confirms them as correct
- Speculations or possibilities unless user confirms them
- Information already implied by other extracted facts

OUTPUT FORMAT:
Return ONLY a JSON array of concise, factual memory strings. Each string should be a complete statement that would make sense in isolation.

EXAMPLES:
[
  "User experiencing 'Connection timeout' error with API v2.3.1 when calling /auth endpoint",
  "User's production environment runs on AWS us-east-1 with Node.js 18.12",
  "User tried increasing timeout to 30s - did not resolve the issue",
  "User prefers detailed technical explanations over simplified summaries",
  "User's team has a critical deployment deadline on Friday, December 15",
  "User is the lead developer responsible for API integrations"
]

Conversation:
User: {{user_msg}}
Bot: {{bot_msg}}

Extracted memories (JSON array only):"""