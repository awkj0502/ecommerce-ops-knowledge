"use client";

import React, { useEffect, useRef, useState } from "react";
import { useSearchParams } from "next/navigation";
import { RemoteRunnable } from "@langchain/core/runnables/remote";
import { applyPatch } from "@langchain/core/utils/json_patch";

import { EmptyState } from "./EmptyState";
import { ChatMessageBubble, Message } from "./ChatMessageBubble";
import { AutoResizeTextarea } from "./AutoResizeTextarea";
import { marked } from "marked";
import { Renderer } from "marked";
import hljs from "highlight.js";
import "highlight.js/styles/github.css";

import "react-toastify/dist/ReactToastify.css";
import {
  Heading,
  Flex,
  IconButton,
  InputGroup,
  InputRightElement,
  Spinner,
  Tooltip,
  Box,
  Text,
  HStack,
  VStack,
  Select,
  Container,
} from "@chakra-ui/react";
import { ArrowUpIcon } from "@chakra-ui/icons";
import { Source } from "./SourceBubble";
import { apiBaseUrl } from "../utils/constants";

const defaultLlmValue = "openai_gpt_3_5_turbo";

type ChatMode = "rag" | "agent" | "intent_agent";

interface ModeConfig {
  key: ChatMode;
  label: string;
  description: string;
  tooltip: string;
  endpoint: string;
  useRemoteRunnable: boolean;
  useSSE: boolean;
  color: string;
  bg: string;
}

const CHAT_MODES: ModeConfig[] = [
  {
    key: "rag",
    label: "基础RAG",
    description: "知识库检索",
    tooltip: "传统检索增强生成，简单高效，适合单纯的知识库问答",
    endpoint: "/rag/chat/stream",
    useRemoteRunnable: false,
    useSSE: true,
    color: "#38A169",
    bg: "green.50",
  },
  {
    key: "agent",
    label: "Agent多数据源",
    description: "多工具调用",
    tooltip: "多工具智能选择（知识库/网页/数据库/计算器）",
    endpoint: "/agent/chat/stream",
    useRemoteRunnable: false,
    useSSE: true,
    color: "#805AD5",
    bg: "purple.50",
  },
  {
    key: "intent_agent",
    label: "意图识别+Agent",
    description: "智能路由",
    tooltip: "意图识别+Agent多数据源多工具智能选择（知识库/网页/数据库/计算器）",
    endpoint: "/intent_agent/chat/stream",
    useRemoteRunnable: false,
    useSSE: true,
    color: "#DD6B20",
    bg: "orange.50",
  },
];

const MODEL_OPTIONS = [
  { value: "openai_gpt_3_5_turbo", label: "GPT-3.5 Turbo" },
  { value: "anthropic_claude_3_haiku", label: "Claude 3 Haiku" },
  { value: "google_gemini_pro", label: "Gemini Pro" },
  { value: "fireworks_mixtral", label: "Mixtral" },
  { value: "cohere_command", label: "Cohere Command" },
];

export function ChatWindow(props: { conversationId: string }) {
  const conversationId = props.conversationId;
  const searchParams = useSearchParams();
  const messageContainerRef = useRef<HTMLDivElement | null>(null);
  const [messages, setMessages] = useState<Array<Message>>([]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [llm, setLlm] = useState(searchParams.get("llm") ?? defaultLlmValue);
  const [llmIsLoading, setLlmIsLoading] = useState(true);
  const [chatMode, setChatMode] = useState<ChatMode>("intent_agent");
  const currentModeConfig = CHAT_MODES.find(m => m.key === chatMode) || CHAT_MODES[2];
  
  useEffect(() => {
    setLlm(searchParams.get("llm") ?? defaultLlmValue);
    const modeParam = searchParams.get("mode") as ChatMode;
    if (modeParam && CHAT_MODES.some(m => m.key === modeParam)) {
      setChatMode(modeParam);
    }
    setLlmIsLoading(false);
  }, []);

  const [chatHistory, setChatHistory] = useState<{ human: string; ai: string }[]>([]);

  const sendMessage = async (message?: string) => {
    if (messageContainerRef.current) {
      messageContainerRef.current.classList.add("grow");
    }
    if (isLoading) return;
    const messageValue = message ?? input;
    if (messageValue === "") return;
    setInput("");
    setMessages((prevMessages) => [
      ...prevMessages,
      { id: Math.random().toString(), content: messageValue, role: "user" },
    ]);
    setIsLoading(true);

    let accumulatedMessage = "";
    let runId: string | undefined = undefined;
    let sources: Source[] | undefined = undefined;
    let messageIndex: number | null = null;

    let renderer = new Renderer();
    renderer.paragraph = (text) => text + "\n";
    renderer.list = (text) => `${text}\n\n`;
    renderer.listitem = (text) => `\n• ${text}`;
    renderer.code = (code, language) => {
      const validLanguage = hljs.getLanguage(language || "") ? language : "plaintext";
      const highlightedCode = hljs.highlight(validLanguage || "plaintext", code).value;
      return `<pre class="highlight bg-gray-50" style="padding: 10px; border-radius: 5px; overflow: auto; overflow-wrap: anywhere; white-space: pre-wrap; max-width: 100%; display: block; line-height: 1.5; border: 1px solid #e2e8f0"><code class="${language}" style="color: #2d3748; font-size: 13px; ">${highlightedCode}</code></pre>`;
    };
    marked.setOptions({ renderer });
    
    try {
      const modeConfig = CHAT_MODES.find(m => m.key === chatMode) || CHAT_MODES[2];
      
      if (modeConfig.useRemoteRunnable) {
        const sourceStepName = "FindDocs";
        let streamedResponse: Record<string, any> = {};
        const remoteChain = new RemoteRunnable({
          url: apiBaseUrl + modeConfig.endpoint,
          options: { timeout: 180000 },
        });
        const llmDisplayName = llm ?? defaultLlmValue;
        const streamLog = await remoteChain.streamLog(
          { question: messageValue, chat_history: chatHistory, thread_id: conversationId },
          { configurable: { llm: llmDisplayName }, tags: ["model:" + llmDisplayName, "mode:" + chatMode], metadata: { conversation_id: conversationId, llm: llmDisplayName, mode: chatMode } },
          { includeNames: [sourceStepName] },
        );
        for await (const chunk of streamLog) {
          streamedResponse = applyPatch(streamedResponse, chunk.ops, undefined, false).newDocument;
          if (Array.isArray(streamedResponse?.logs?.[sourceStepName]?.final_output?.output)) {
            sources = streamedResponse.logs[sourceStepName].final_output.output.map((doc: Record<string, any>) => ({ url: doc.metadata.source, title: doc.metadata.title }));
          }
          if (streamedResponse.id !== undefined) runId = streamedResponse.id;
          if (Array.isArray(streamedResponse?.streamed_output)) accumulatedMessage = streamedResponse.streamed_output.join("");
          const parsedResult = marked.parse(accumulatedMessage);
          setMessages((prevMessages) => {
            let newMessages = [...prevMessages];
            if (messageIndex === null || newMessages[messageIndex] === undefined) {
              messageIndex = newMessages.length;
              newMessages.push({ id: Math.random().toString(), content: parsedResult.trim(), runId, sources, role: "assistant" });
            } else {
              newMessages[messageIndex].content = parsedResult.trim();
              newMessages[messageIndex].runId = runId;
              newMessages[messageIndex].sources = sources;
            }
            return newMessages;
          });
        }
      } else if (modeConfig.useSSE) {
        const response = await fetch(apiBaseUrl + modeConfig.endpoint, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question: messageValue, thread_id: conversationId, chat_history: chatHistory }),
        });
        if (!response.ok) throw new Error(`HTTP error! status: ${response.status}`);
        
        const reader = response.body?.getReader();
        const decoder = new TextDecoder();
        
        if (reader) {
          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            const text = decoder.decode(value, { stream: true });
            const lines = text.split("\n");
            for (const line of lines) {
              if (line.startsWith("data: ")) {
                try {
                  const data = JSON.parse(line.slice(6));
                  if (data.type === "status") {
                    const parsedStatus = marked.parse(`*${data.content}*`);
                    setMessages((prevMessages) => {
                      let newMessages = [...prevMessages];
                      if (messageIndex === null || newMessages[messageIndex] === undefined) {
                        messageIndex = newMessages.length;
                        newMessages.push({ id: Math.random().toString(), content: parsedStatus.trim(), runId: undefined, sources: undefined, role: "assistant" });
                      } else {
                        newMessages[messageIndex].content = parsedStatus.trim();
                      }
                      return newMessages;
                    });
                  } else if (data.type === "token") {
                    accumulatedMessage += data.content;
                    const parsedResult = marked.parse(accumulatedMessage);
                    setMessages((prevMessages) => {
                      let newMessages = [...prevMessages];
                      if (messageIndex === null || newMessages[messageIndex] === undefined) {
                        messageIndex = newMessages.length;
                        newMessages.push({ id: Math.random().toString(), content: parsedResult.trim(), runId: undefined, sources: undefined, role: "assistant" });
                      } else {
                        newMessages[messageIndex].content = parsedResult.trim();
                      }
                      return newMessages;
                    });
                  } else if (data.type === "error") {
                    throw new Error(data.content);
                  }
                } catch (parseError) {
                  console.warn("SSE parse error:", parseError);
                }
              }
            }
          }
        }
      } else {
        const response = await fetch(apiBaseUrl + modeConfig.endpoint, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question: messageValue, thread_id: conversationId, chat_history: chatHistory }),
        });
        if (!response.ok) throw new Error(`HTTP error! status: ${response.status}`);
        const data = await response.json();
        accumulatedMessage = data.response || "抱歉，系统暂时无法回答。";
        const parsedResult = marked.parse(accumulatedMessage);
        setMessages((prevMessages) => [...prevMessages, { id: Math.random().toString(), content: parsedResult.trim(), runId: undefined, sources: undefined, role: "assistant" }]);
      }
      
      setChatHistory((prev) => [...prev, { human: messageValue, ai: accumulatedMessage }]);
      setIsLoading(false);
    } catch (e) {
      setMessages((prevMessages) => prevMessages.slice(0, -1));
      setIsLoading(false);
      setInput(messageValue);
      throw e;
    }
  };

  const insertUrlParam = (key: string, value?: string) => {
    if (window.history.pushState) {
      const searchParams = new URLSearchParams(window.location.search);
      searchParams.set(key, value ?? "");
      const newurl = window.location.protocol + "//" + window.location.host + window.location.pathname + "?" + searchParams.toString();
      window.history.pushState({ path: newurl }, "", newurl);
    }
  };

  const handleModeChange = (mode: ChatMode) => {
    setChatMode(mode);
    insertUrlParam("mode", mode);
  };

  return (
    <Box 
      h="100vh" 
      w="100vw"
      bg="gray.50"
      display="flex"
      flexDirection="column"
      overflow="hidden" 
    >
      {/* 顶部导航栏 */}
      <Box 
        bg="white"
        borderBottom="1px solid" 
        borderColor="gray.200"
        boxShadow="sm"
        flexShrink={0}
        zIndex={10}
      >
        <Container maxW="1200px" py={2}>
          <Flex justify="space-between" align="center" h="50px">
            <HStack spacing={3} w="300px">
              <Box 
                w={10} h={10}
                bgGradient="linear(to-br, orange.400, orange.600)"
                borderRadius="lg"
                display="flex"
                alignItems="center"
                justifyContent="center"
                fontSize="xl"
                color="white"
                boxShadow="md"
              >
                📚
              </Box>
              <VStack align="start" spacing={0}>
                <Heading size="md" color="gray.800" fontWeight="bold">
                  电商运营知识库
                </Heading>
                <Text fontSize="xs" color="gray.500">
                  专业电商问答助手
                </Text>
              </VStack>
            </HStack>

            <Flex justify="center" flex="1">
              <HStack bg="gray.100" p={1} borderRadius="lg" spacing={1}>
                {CHAT_MODES.map((mode) => (
                  <Tooltip 
                    key={mode.key} 
                    label={mode.tooltip}
                    placement="bottom"
                    hasArrow
                    bg="gray.700"
                    color="white"
                  >
                    <Box
                      as="button"
                      onClick={() => handleModeChange(mode.key)}
                      px={3}
                      py={1.5}
                      borderRadius="md"
                      bg={chatMode === mode.key ? "white" : "transparent"}
                      color={chatMode === mode.key ? mode.color : "gray.500"}
                      fontSize="xs"
                      fontWeight={chatMode === mode.key ? "bold" : "medium"}
                      boxShadow={chatMode === mode.key ? "sm" : "none"}
                      transition="all 0.2s"
                      _hover={{ color: mode.color }}
                    >
                      {mode.label}
                    </Box>
                  </Tooltip>
                ))}
              </HStack>
            </Flex>

            <HStack spacing={3} w="300px" justify="flex-end">
              <Text fontSize="xs" color="gray.500">模型:</Text>
              {llmIsLoading ? (
                <Spinner size="xs" color="orange.400" />
              ) : (
                <Select
                  value={llm}
                  onChange={(e) => {
                    insertUrlParam("llm", e.target.value);
                    setLlm(e.target.value);
                  }}
                  size="xs"
                  w="140px"
                  bg="white"
                  border="1px solid"
                  borderColor="gray.200"
                  color="gray.700"
                  borderRadius="md"
                  _hover={{ borderColor: "orange.400" }}
                  _focus={{ borderColor: "orange.400", boxShadow: "none" }}
                >
                  {MODEL_OPTIONS.map(opt => (
                    <option key={opt.value} value={opt.value}>{opt.label}</option>
                  ))}
                </Select>
              )}
            </HStack>
          </Flex>
        </Container>
      </Box>

      {/* 主内容区域 */}
      <Container 
        maxW="900px" 
        flex="1"
        display="flex" 
        flexDirection="column" 
        py={4}
        overflow="hidden" 
      >
        {/* 欢迎信息（无消息时显示） */}
        {messages.length === 0 && (
          <VStack spacing={2} pt={6} align="center">
            <Heading size="lg" color="gray.800" textAlign="center">
              👋 你好，我是电商运营助手
            </Heading>
            <Text color="gray.500" textAlign="center" maxW="500px" mb={2}>
              基于 RAG 技术，我可以为您解答拼多多规则、选品、运营等专业问题。
            </Text>
            <EmptyState onChoice={(q) => sendMessage(q)} />
          </VStack>
        )}

        {/* 消息列表 */}
        {messages.length > 0 && (
          <Box
            ref={messageContainerRef}
            flex="1"
            overflowY="auto"
            display="flex"
            flexDirection="column-reverse"
            px={4}
            minH="0" 
            css={{
              '&::-webkit-scrollbar': { width: '6px' },
              '&::-webkit-scrollbar-track': { background: 'transparent' },
              '&::-webkit-scrollbar-thumb': { background: '#CBD5E0', borderRadius: '3px' },
            }}
          >
            {[...messages].reverse().map((m, index) => (
              <ChatMessageBubble
                key={m.id}
                message={{ ...m }}
                aiEmoji="🤖"
                isMostRecent={index === 0}
                messageCompleted={!isLoading}
              />
            ))}
          </Box>
        )}

        {/* 输入区域 - 始终显示，固定在底部 */}
        <Box mt="auto" pt={4} pb={4} flexShrink={0}>
          <Box
            bg="white"
            borderRadius="2xl"
            boxShadow="lg"
            border="1px solid"
            borderColor="gray.200"
            p={2}
            _focusWithin={{
              borderColor: "blue.400",
              boxShadow: "0 0 0 3px rgba(66, 153, 225, 0.2)",
            }}
            transition="all 0.2s"
          >
            <InputGroup size="lg">
              <AutoResizeTextarea
                value={input}
                maxRows={5}
                marginRight={"50px"}
                placeholder="输入您的问题，例如：拼多多如何提升店铺权重？"
                textColor="gray.800"
                border="none"
                bg="transparent"
                _focus={{ boxShadow: "none" }}
                _placeholder={{ color: "gray.400" }}
                py={3}
                px={4}
                fontSize="md"
                resize="none"
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    sendMessage();
                  } else if (e.key === "Enter" && e.shiftKey) {
                    e.preventDefault();
                    setInput(input + "\n");
                  }
                }}
              />
              <InputRightElement h="full" pr={2}>
                <IconButton
                  bg={input.trim() ? "blue.500" : "gray.100"}
                  color={input.trim() ? "white" : "gray.400"}
                  rounded="xl"
                  aria-label="Send"
                  icon={isLoading ? <Spinner size="sm" /> : <ArrowUpIcon />}
                  size="md"
                  isDisabled={!input.trim() && !isLoading}
                  _hover={{
                    bg: input.trim() ? "blue.600" : "gray.100",
                    transform: input.trim() ? "translateY(-1px)" : "none",
                  }}
                  _active={{ transform: "scale(0.95)" }}
                  transition="all 0.2s"
                  onClick={(e) => {
                    e.preventDefault();
                    sendMessage();
                  }}
                />
              </InputRightElement>
            </InputGroup>
          </Box>
          <Text fontSize="xs" color="gray.400" textAlign="center" mt={2}>
            Enter 发送 · Shift + Enter 换行
          </Text>
        </Box>
      </Container>
    </Box>
  );
}
