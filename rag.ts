/// <reference types="node" />
import { createAgent, tool } from "langchain";
import * as z from "zod";
import { ChatOllama, OllamaEmbeddings } from "@langchain/ollama";
import { access, mkdir, readdir, readFile, writeFile } from "node:fs/promises";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { Document } from "@langchain/core/documents";
import { join, extname } from "path";
import { createHash } from "node:crypto";
import { PDFParse } from "pdf-parse";
import mammoth from "mammoth";

// 1. 准备一份“本地知识库”
async function loadKnowledgeDocs() {
  const knowledgeDir = join(process.cwd(), "knowledge");
  const filenames = await readdir(knowledgeDir);

  const supportedFiles = filenames.filter((filename) => {
    const ext = extname(filename).toLowerCase();
    return [".txt", ".md", ".pdf", ".docx"].includes(ext);
  });

  const allDocs: Document[] = [];

  for (const filename of supportedFiles) {
    const filePath = join(knowledgeDir, filename);
    const ext = extname(filename).toLowerCase();

    if (ext === ".txt" || ext === ".md") {
      const content = await readFile(filePath, "utf-8");
      allDocs.push(
        new Document({
          pageContent: content,
          metadata: {
            source: filename,
            type: ext.slice(1),
          },
        })
      );
      continue;
    }

    if (ext === ".pdf") {
      const pdfBuffer = await readFile(filePath);
      const pdfParser = new PDFParse({ data: new Uint8Array(pdfBuffer) });
      const pdfResult = await pdfParser.getText();
      await pdfParser.destroy();

      allDocs.push(
        new Document({
          pageContent: pdfResult.text,
          metadata: {
            source: filename,
            type: "pdf",
          },
        })
      );
      continue;
    }

    if (ext === ".docx") {
      const docxBuffer = await readFile(filePath);
      const docxResult = await mammoth.extractRawText({ buffer: docxBuffer });

      allDocs.push(
        new Document({
          pageContent: docxResult.value,
          metadata: {
            source: filename,
            type: "docx",
          },
        })
      );
    }
  }

  return allDocs;
}
  
  const rawDocs = await loadKnowledgeDocs();

// 2. 切分文档
const splitter = new RecursiveCharacterTextSplitter({
  chunkSize: 120,
  chunkOverlap: 20,
});

const splitDocs = await splitter.splitDocuments(rawDocs);

// 3. embedding 模型
const embeddings = new OllamaEmbeddings({
  model: "nomic-embed-text",
  baseUrl: "http://localhost:11434",
});

// 4. 建立持久化向量库
const vectorStoreDir = join(process.cwd(), ".vectorstore");
const vectorStoreFile = join(vectorStoreDir, "store.json");

type StoredVectorDoc = {
  pageContent: string;
  metadata: Record<string, unknown>;
  embedding: number[];
};

type StoredVectorIndex = {
  docsSignature: string;
  items: StoredVectorDoc[];
};

function cosineSimilarity(a: number[], b: number[]) {
  let dot = 0;
  let normA = 0;
  let normB = 0;

  for (let i = 0; i < a.length; i += 1) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }

  if (normA === 0 || normB === 0) {
    return 0;
  }

  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

function buildDocsSignature(docs: Document[]) {
  return createHash("sha256")
    .update(
      JSON.stringify(
        docs.map((doc) => ({
          pageContent: doc.pageContent,
          metadata: doc.metadata,
        }))
      )
    )
    .digest("hex");
}

async function exists(path: string) {
  try {
    await access(path);
    return true;
  } catch {
    return false;
  }
}

function createPersistentVectorStore(index: StoredVectorIndex) {
  return {
    async similaritySearch(query: string, k: number) {
      const queryEmbedding = await embeddings.embedQuery(query);

      return index.items
        .map((item) => ({
          score: cosineSimilarity(queryEmbedding, item.embedding),
          doc: new Document({
            pageContent: item.pageContent,
            metadata: item.metadata,
          }),
        }))
        .sort((a, b) => b.score - a.score)
        .slice(0, k)
        .map((item) => item.doc);
    },
  };
}

async function readStoredIndex() {
  if (!(await exists(vectorStoreFile))) {
    return null;
  }

  const content = await readFile(vectorStoreFile, "utf-8");
  return JSON.parse(content) as StoredVectorIndex;
}

async function writeStoredIndex(index: StoredVectorIndex) {
  await mkdir(vectorStoreDir, { recursive: true });
  await writeFile(vectorStoreFile, JSON.stringify(index), "utf-8");
}

async function buildStoredIndex(docs: Document[]) {
  console.log("🛠️ 首次构建向量库并保存到磁盘...");
  const pageContents = docs.map((doc) => doc.pageContent);
  const vectors = await embeddings.embedDocuments(pageContents);
  const docsSignature = buildDocsSignature(docs);

  const index: StoredVectorIndex = {
    docsSignature,
    items: docs.map((doc, idx) => ({
      pageContent: doc.pageContent,
      metadata: doc.metadata,
      embedding: vectors[idx],
    })),
  };

  await writeStoredIndex(index);
  return index;
}

async function getVectorStore() {
  const docsSignature = buildDocsSignature(splitDocs);
  const storedIndex = await readStoredIndex();

  if (storedIndex && storedIndex.docsSignature === docsSignature) {
    console.log("📦 加载本地持久化向量库...");
    return createPersistentVectorStore(storedIndex);
  }

  if (storedIndex) {
    console.log("♻️ 检测到知识库已变更，重新构建向量库...");
  }

  const rebuiltIndex = await buildStoredIndex(splitDocs);
  return createPersistentVectorStore(rebuiltIndex);
}

const vectorStore = await getVectorStore();

// 5. 做成一个“检索工具”
const searchKnowledgeBase = tool(
  async ({ query }) => {
    const results = await vectorStore.similaritySearch(query, 3);

    if (results.length === 0) {
      return "未检索到相关资料。";
    }

    return results
      .map((doc, index) => {
        const source = doc.metadata?.source ?? "unknown";
        return `[片段${index + 1}] 来源: ${source}\n${doc.pageContent}`;
      })
      .join("\n\n");
  },
  {
    name: "search_knowledge_base",
    description: "搜索本地知识库，回答和 LangChain / RAG / Ollama 相关的问题",
    schema: z.object({
      query: z.string().describe("要检索的查询问题"),
    }),
  }
);

// 6. 聊天模型
const model = new ChatOllama({
  model: "glm-5:cloud",
  baseUrl: "http://localhost:11434",
  temperature: 0.2,
});

// 7. 可选：结构化输出
const responseFormat = z.object({
  answer: z.string().describe("基于知识库生成的最终回答"),
  used_sources: z.array(z.string()).describe("使用到的来源文件名"),
  confidence: z.enum(["high", "medium", "low"]).describe("回答置信度"),
});

// 8. 系统提示词
const systemPrompt = `
你是一个基于知识库回答问题的助手。

规则：
1. 只要是知识问答，优先调用 search_knowledge_base 工具。
2. 回答必须尽量基于检索结果，不要胡编。
3. 如果检索结果不足以支持答案，要明确说“知识库中没有足够信息”。
4. 最终请按结构化格式输出。
`;

// 9. 创建 agent
const agent = createAgent({
  model,
  tools: [searchKnowledgeBase],
  systemPrompt,
  responseFormat,
});

async function main() {
  const response = await agent.invoke({
    messages: [
      {
        role: "user",
        content: "RAG 的核心流程是什么？LangChain 里 responseFormat 有什么用？LangChain 支持哪些能力？什么是向量数据库？我的笔记里怎么定义 responseFormat？",
      },
    ],
  });

  console.log("\n=== 完整消息 ===");
  console.log(response.messages);

  console.log("\n=== 结构化输出 ===");
  console.log(response.structuredResponse);

  if (response.structuredResponse) {
    console.log("\n回答：");
    console.log(response.structuredResponse.answer);

    console.log("\n来源：");
    console.log(response.structuredResponse.used_sources);

    console.log("\n置信度：");
    console.log(response.structuredResponse.confidence);
  }
}

main().catch(console.error);