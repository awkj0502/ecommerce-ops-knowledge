import { MouseEvent } from "react";
import {
  Box,
  SimpleGrid,
  Text,
  HStack,
} from "@chakra-ui/react";

const EXAMPLE_QUESTIONS = [
  {
    question: "拼多多有哪些常见的违规行为？",
    icon: "⚠️",
    category: "平台规则",
    color: "#E53E3E",
  },
  {
    question: "如何提高店铺的DSR评分？",
    icon: "⭐",
    category: "店铺优化",
    color: "#D69E2E",
  },
  {
    question: "新店如何获取免费流量？",
    icon: "📈",
    category: "流量运营",
    color: "#38A169",
  },
  {
    question: "电商选品有哪些方法和技巧？",
    icon: "🎯",
    category: "选品策略",
    color: "#805AD5",
  },
];

export function EmptyState(props: { onChoice: (question: string) => any }) {
  const handleClick = (question: string) => {
    props.onChoice(question);
  };

  return (
    <Box w="100%" maxW="800px" mt={2}>
      <Text fontSize="sm" color="gray.500" mb={4} textAlign="center" fontWeight="medium">
        试试这些问题开始对话 👇
      </Text>
      
      <SimpleGrid columns={{ base: 1, md: 2 }} spacing={3}>
        {EXAMPLE_QUESTIONS.map((item, index) => (
          <Box
            key={index}
            onClick={() => handleClick(item.question)}
            bg="white"
            border="1px solid"
            borderColor="gray.200"
            borderRadius="xl"
            p={4}
            cursor="pointer"
            boxShadow="sm"
            transition="all 0.2s"
            _hover={{
              borderColor: "blue.400",
              transform: "translateY(-2px)",
              boxShadow: "md",
            }}
            _active={{
              transform: "translateY(0)",
            }}
          >
            <HStack spacing={3} mb={2}>
              <Box
                w={7}
                h={7}
                bg={`${item.color}15`}
                borderRadius="lg"
                display="flex"
                alignItems="center"
                justifyContent="center"
                fontSize="sm"
              >
                {item.icon}
              </Box>
              <Text fontSize="xs" color={item.color} fontWeight="bold" letterSpacing="wide">
                {item.category}
              </Text>
            </HStack>
            <Text fontSize="sm" color="gray.700" fontWeight="medium" lineHeight="1.5">
              {item.question}
            </Text>
          </Box>
        ))}
      </SimpleGrid>
    </Box>
  );
}
