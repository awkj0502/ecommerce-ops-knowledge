import { toast } from "react-toastify";
import "react-toastify/dist/ReactToastify.css";
import { emojisplosion } from "emojisplosion";
import { useState, useRef } from "react";
import { SourceBubble, Source } from "./SourceBubble";
import {
  VStack,
  Flex,
  HStack,
  Box,
  Button,
  Spacer,
  Text,
  Avatar,
} from "@chakra-ui/react";
import { sendFeedback } from "../utils/sendFeedback";
import { apiBaseUrl } from "../utils/constants";
import { InlineCitation } from "./InlineCitation";

export type Message = {
  id: string;
  createdAt?: Date;
  content: string;
  role: "system" | "user" | "assistant" | "function";
  runId?: string;
  sources?: Source[];
  name?: string;
  function_call?: { name: string };
};

export type Feedback = {
  feedback_id: string;
  run_id: string;
  key: string;
  score: number;
  comment?: string;
};

const filterSources = (sources: Source[]) => {
  const filtered: Source[] = [];
  const urlMap = new Map<string, number>();
  const indexMap = new Map<number, number>();
  sources.forEach((source, i) => {
    const { url } = source;
    const index = urlMap.get(url);
    if (index === undefined) {
      urlMap.set(url, i);
      indexMap.set(i, filtered.length);
      filtered.push(source);
    } else {
      const resolvedIndex = indexMap.get(index);
      if (resolvedIndex !== undefined) {
        indexMap.set(i, resolvedIndex);
      }
    }
  });
  return { filtered, indexMap };
};

const createAnswerElements = (
  content: string,
  filteredSources: Source[],
  sourceIndexMap: Map<number, number>,
  highlighedSourceLinkStates: boolean[],
  setHighlightedSourceLinkStates: React.Dispatch<React.SetStateAction<boolean[]>>,
) => {
  const matches = Array.from(content.matchAll(/\[\^?\$?{?(\d+)}?\^?\]/g));
  const elements: JSX.Element[] = [];
  let prevIndex = 0;

  matches.forEach((match) => {
    const sourceNum = parseInt(match[1], 10);
    const resolvedNum = sourceIndexMap.get(sourceNum) ?? 10;
    if (match.index !== null && resolvedNum < filteredSources.length) {
      elements.push(
        <span key={`content:${prevIndex}`} dangerouslySetInnerHTML={{ __html: content.slice(prevIndex, match.index) }} />
      );
      elements.push(
        <InlineCitation
          key={`citation:${prevIndex}`}
          source={filteredSources[resolvedNum]}
          sourceNumber={resolvedNum}
          highlighted={highlighedSourceLinkStates[resolvedNum]}
          onMouseEnter={() => setHighlightedSourceLinkStates(filteredSources.map((_, i) => i === resolvedNum))}
          onMouseLeave={() => setHighlightedSourceLinkStates(filteredSources.map(() => false))}
        />
      );
      prevIndex = (match?.index ?? 0) + match[0].length;
    }
  });
  elements.push(<span key={`content:${prevIndex}`} dangerouslySetInnerHTML={{ __html: content.slice(prevIndex) }} />);
  return elements;
};

export function ChatMessageBubble(props: {
  message: Message;
  aiEmoji?: string;
  isMostRecent: boolean;
  messageCompleted: boolean;
}) {
  const { role, content, runId } = props.message;
  const isUser = role === "user";
  const [isLoading, setIsLoading] = useState(false);
  const [traceIsLoading, setTraceIsLoading] = useState(false);
  const [feedback, setFeedback] = useState<Feedback | null>(null);
  const [comment, setComment] = useState("");
  const upButtonRef = useRef(null);
  const downButtonRef = useRef(null);

  const cumulativeOffset = function (element: HTMLElement | null) {
    var top = 0, left = 0;
    do {
      top += element?.offsetTop || 0;
      left += element?.offsetLeft || 0;
      element = (element?.offsetParent as HTMLElement) || null;
    } while (element);
    return { top, left };
  };

  const sendUserFeedback = async (score: number, key: string) => {
    let run_id = runId;
    if (run_id === undefined || isLoading) return;
    setIsLoading(true);
    try {
      const data = await sendFeedback({ score, runId: run_id, key, feedbackId: feedback?.feedback_id, comment, isExplicit: true });
      if (data.code === 200) {
        setFeedback({ run_id, score, key, feedback_id: data.feedbackId });
        score == 1 ? animateButton("upButton") : animateButton("downButton");
        if (comment) setComment("");
      }
    } catch (e: any) {
      console.error("Error:", e);
      toast.error(e.message);
    }
    setIsLoading(false);
  };

  const viewTrace = async () => {
    try {
      setTraceIsLoading(true);
      const response = await fetch(apiBaseUrl + "/get_trace", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ run_id: runId }),
      });
      const data = await response.json();
      if (data.code === 400) {
        toast.error("Unable to view trace");
        throw new Error("Unable to view trace");
      } else {
        window.open(data.replace(/['"]+/g, ""), "_blank");
        setTraceIsLoading(false);
      }
    } catch (e: any) {
      console.error("Error:", e);
      setTraceIsLoading(false);
      toast.error(e.message);
    }
  };

  const sources = props.message.sources ?? [];
  const { filtered: filteredSources, indexMap: sourceIndexMap } = filterSources(sources);
  const [highlighedSourceLinkStates, setHighlightedSourceLinkStates] = useState(filteredSources.map(() => false));
  
  const answerElements = role === "assistant"
    ? createAnswerElements(content, filteredSources, sourceIndexMap, highlighedSourceLinkStates, setHighlightedSourceLinkStates)
    : [];

  const animateButton = (buttonId: string) => {
    let button: HTMLButtonElement | null = buttonId === "upButton" ? upButtonRef.current : downButtonRef.current;
    if (!button) return;
    button.classList.add("animate-ping");
    setTimeout(() => button?.classList.remove("animate-ping"), 500);
    emojisplosion({
      emojiCount: 10,
      uniqueness: 1,
      position: () => {
        const offset = cumulativeOffset(button);
        return { x: offset.left + (button?.clientWidth || 0) / 2, y: offset.top + (button?.clientHeight || 0) / 2 };
      },
      emojis: buttonId === "upButton" ? ["👍"] : ["👎"],
    });
  };

  // 用户消息 - 右侧显示
  if (isUser) {
    return (
      <Flex w="100%" justify="flex-end" mb={6}>
        <HStack spacing={3} align="start" maxW="75%">
          <Box
            bg="blue.500"
            color="white"
            px={4}
            py={2.5}
            borderRadius="2xl"
            borderTopRightRadius="sm"
            boxShadow="md"
          >
            <Text fontSize="md" lineHeight="1.6" whiteSpace="pre-wrap">
              {content}
            </Text>
          </Box>
          <Avatar 
            size="sm" 
            name="User" 
            src="https://bit.ly/broken-link" 
            bg="gray.300"
            icon={<Text fontSize="xs">👤</Text>}
          />
        </HStack>
      </Flex>
    );
  }

  // AI 消息 - 左侧显示
  return (
    <Flex w="100%" justify="flex-start" mb={6}>
      <HStack spacing={3} align="start" w="100%">
        <Avatar 
          size="sm" 
          name="AI" 
          bg="orange.400"
          icon={<Text fontSize="sm">🛍️</Text>}
        />
        <VStack align="start" maxW="85%" spacing={3} flex="1">
          {/* 参考来源 */}
          {filteredSources.length > 0 && (
            <Box
              w="100%"
              p={3}
              bg="orange.50"
              borderRadius="xl"
              border="1px solid"
              borderColor="orange.100"
            >
              <Text fontSize="xs" color="orange.600" fontWeight="bold" mb={2}>
                📚 参考来源
              </Text>
              <HStack spacing={2} overflowX="auto" pb={1} css={{
                '&::-webkit-scrollbar': { height: '4px' },
                '&::-webkit-scrollbar-thumb': { background: '#CBD5E0', borderRadius: '2px' },
              }}>
                {filteredSources.map((source, index) => (
                  <Box key={index} flexShrink={0} minW="140px">
                    <SourceBubble
                      source={source}
                      highlighted={highlighedSourceLinkStates[index]}
                      onMouseEnter={() => setHighlightedSourceLinkStates(filteredSources.map((_, i) => i === index))}
                      onMouseLeave={() => setHighlightedSourceLinkStates(filteredSources.map(() => false))}
                      runId={runId}
                    />
                  </Box>
                ))}
              </HStack>
            </Box>
          )}

          {/* 回答内容 */}
          <Box
            bg="white"
            px={5}
            py={4}
            borderRadius="2xl"
            borderTopLeftRadius="sm"
            boxShadow="sm"
            border="1px solid"
            borderColor="gray.100"
            w="fit-content"
          >
            <Box 
              className="whitespace-pre-wrap" 
              color="gray.800" 
              fontSize="md" 
              lineHeight="1.8"
              sx={{
                '& p': { mb: 2 },
                '& ul, & ol': { pl: 4, mb: 2 },
                '& li': { mb: 1 },
                '& pre': { my: 2, bg: 'gray.50', p: 2, borderRadius: 'md', overflowX: 'auto' },
                '& code': { bg: 'gray.100', px: 1, borderRadius: 'md', fontSize: 'sm', color: 'red.500' },
              }}
            >
              {answerElements}
            </Box>
          </Box>

          {/* 反馈按钮 */}
          {props.isMostRecent && props.messageCompleted && (
            <HStack spacing={2} opacity={0.6} _hover={{ opacity: 1 }} transition="opacity 0.2s">
              <Button
                ref={upButtonRef}
                size="xs"
                variant="ghost"
                color="gray.500"
                _hover={{ bg: "gray.100", color: "green.500" }}
                onClick={() => {
                  if (feedback === null && props.message.runId) {
                    sendUserFeedback(1, "user_score");
                    animateButton("upButton");
                  } else {
                    toast.error("已经提交过反馈了");
                  }
                }}
              >
                👍
              </Button>
              <Button
                ref={downButtonRef}
                size="xs"
                variant="ghost"
                color="gray.500"
                _hover={{ bg: "gray.100", color: "red.500" }}
                onClick={() => {
                  if (feedback === null && props.message.runId) {
                    sendUserFeedback(0, "user_score");
                    animateButton("downButton");
                  } else {
                    toast.error("已经提交过反馈了");
                  }
                }}
              >
                👎
              </Button>
              <Spacer />
              <Button
                size="xs"
                variant="ghost"
                color="gray.400"
                fontSize="xs"
                _hover={{ bg: "gray.100", color: "blue.500" }}
                onClick={(e) => {
                  e.preventDefault();
                  viewTrace();
                }}
                isLoading={traceIsLoading}
              >
                🔍 追踪
              </Button>
            </HStack>
          )}
        </VStack>
      </HStack>
    </Flex>
  );
}
