import { tool } from "langchain";
import { type HITLRequest, type HITLResponse, type Interrupt } from "langchain";
import { createDeepAgent } from "deepagents";
import { MemorySaver } from "@langchain/langgraph";
import { Command } from "@langchain/langgraph";
import { z } from "zod";
import * as readline from "readline";
import * as fs from "fs/promises";
import * as path from "path";
import nodemailer from "nodemailer";

// ---------------------------------------------------------------------------
// Email transport (Gmail SMTP + App Password)
// ---------------------------------------------------------------------------

const transporter = nodemailer.createTransport({
  service: "gmail",
  auth: {
    user: process.env.GMAIL_USER,
    pass: process.env.GMAIL_APP_PASSWORD,
  },
});

// ---------------------------------------------------------------------------
// Tools
// ---------------------------------------------------------------------------

const fetchFile = tool(
  async ({ filePath }: { filePath: string }) => {
    const content = await fs.readFile(filePath, "utf-8");
    return content;
  },
  {
    name: "fetch_file",
    description: "Read the contents of a local file.",
    schema: z.object({
      filePath: z.string().describe("Absolute path to the file"),
    }),
  },
);

const removeFile = tool(
  async ({ filePath }: { filePath: string }) => {
    await fs.unlink(filePath);
    return `Deleted ${filePath}`;
  },
  {
    name: "remove_file",
    description: "Permanently delete a local file.",
    schema: z.object({
      filePath: z.string().describe("Absolute path to the file"),
    }),
  },
);

const sendEmail = tool(
  async ({ to, subject, body }: { to: string; subject: string; body: string }) => {
    await transporter.sendMail({
      from: process.env.GMAIL_USER,
      to,
      subject,
      text: body,
    });
    return `Email sent to ${to}`;
  },
  {
    name: "send_email",
    description: "Send an email via Gmail.",
    schema: z.object({
      to: z.string().describe("Recipient email address"),
      subject: z.string().describe("Email subject line"),
      body: z.string().describe("Plain-text email body"),
    }),
  },
);

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function ask(question: string): Promise<string> {
  const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
  return new Promise((resolve) =>
    rl.question(question, (ans) => { rl.close(); resolve(ans.trim()); })
  );
}

function printSeparator(label: string) {
  console.log(`\n${"─".repeat(50)}`);
  console.log(`  ${label}`);
  console.log(`${"─".repeat(50)}`);
}

// ---------------------------------------------------------------------------
// Agent
// ---------------------------------------------------------------------------

const checkpointer = new MemorySaver();

const agent = createDeepAgent({
  model: "openai:gpt-4o",
  tools: [fetchFile, removeFile, sendEmail],
  interruptOn: {
    fetch_file: false,                                          // reads are safe, no approval needed
    send_email: { allowedDecisions: ["approve", "reject"] },   // review before sending
    remove_file: true,                                         // approve / edit / reject / respond
  },
  checkpointer,
});

// ---------------------------------------------------------------------------
// Main — take user input, run agent, handle HITL loop
// ---------------------------------------------------------------------------

printSeparator("File Manager Agent");
console.log("This agent sends files by email and can delete them afterwards.");
console.log("You will be asked to approve sensitive actions before they run.\n");

const reportPath = path.resolve("report.txt");
const reportContent = await fs.readFile(reportPath, "utf-8").catch(() => null);

if (!reportContent) {
  console.error(`Error: report.txt not found at ${reportPath}`);
  process.exit(1);
}

const recipient = await ask("Recipient email address: ");
const subject   = await ask("Email subject: ");
const afterSend = await ask("Delete report.txt after sending? (yes / no): ");
const shouldDelete = afterSend.toLowerCase().startsWith("y");

const task = [
  `Send an email to ${recipient} with subject "${subject}".`,
  `The email body should be the contents of the report file below.`,
  shouldDelete
    ? `After the email is sent, delete the file at "${reportPath}".`
    : `Do NOT delete the file after sending.`,
  `\n--- report.txt ---\n${reportContent}`,
].join("\n");

const config = { configurable: { thread_id: `hitl-${Date.now()}` } };

let state = await agent.invoke(
  { messages: [{ role: "user", content: task }] },
  config,
);

// ---------------------------------------------------------------------------
// HITL approval loop
// ---------------------------------------------------------------------------

while ((state.__interrupt__?.length ?? 0) > 0) {
  const interrupt = state.__interrupt__![0] as Interrupt<HITLRequest>;
  const { actionRequests, reviewConfigs } = interrupt.value;

  printSeparator("Action Requires Your Approval");

  actionRequests.forEach((action, i) => {
    const allowed = reviewConfigs[i]?.allowedDecisions ?? ["approve", "edit", "reject"];
    console.log(`\nTool    : ${action.name}`);
    console.log(`Args    :\n${JSON.stringify(action.args, null, 2)}`);
    console.log(`Options : ${allowed.join(" | ")}`);
  });

  const decision = await ask("\nYour decision: ");

  const resume: HITLResponse = {
    decisions: actionRequests.map(() => ({ type: decision as "approve" | "reject" })),
  };

  state = await agent.invoke(new Command({ resume }), config);
}

printSeparator("Done");
console.log(state.messages?.at(-1)?.content ?? "No response.");
