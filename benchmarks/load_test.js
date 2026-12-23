import http from 'k6/http';
import { check, sleep } from 'k6';

export const options = {
  stages: [
    { duration: '10s', target: 10 }, // ramp up
    { duration: '30s', target: 25 }, // sustained load
    { duration: '10s', target: 0 },  // ramp down
  ],
};

const prompts = [
  'Explain consistent hashing',
  'How does consistent hashing work?',
  'What is a B-tree index in databases?',
  'How do B-tree database indexes work?',
  'Explain TCP three-way handshake',
  'How does the TCP 3-way handshake work?',
  'What is backpressure in Kafka?',
  'Explain backpressure in Apache Kafka',
];

export default function () {
  const prompt = prompts[Math.floor(Math.random() * prompts.length)];
  const payload = JSON.stringify({
    messages: [{ role: 'user', content: prompt }],
  });

  const res = http.post('http://localhost:8000/v1/chat/completions', payload, {
    headers: { 'Content-Type': 'application/json' },
  });

  check(res, {
    'status is 200': (r) => r.status === 200,
    'contains DONE': (r) => r.body.includes('[DONE]'),
  });

  sleep(0.2);
}
