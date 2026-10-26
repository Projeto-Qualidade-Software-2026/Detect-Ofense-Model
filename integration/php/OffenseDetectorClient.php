<?php

declare(strict_types=1);

/**
 * Cliente PHP para a Detect Ofense API.
 * Sem dependências (usa ext-curl). Funciona em PHP puro ou dentro do Laravel.
 *
 * Uso:
 *   $client = new OffenseDetectorClient('http://127.0.0.1:8000', getenv('DETECT_API_KEY'));
 *   $r = $client->analyze('texto do comentário', 'comentario-123');
 *   if ($r['status'] === 'blocked') { ... }
 *   $r['label']         // NAO_OFENSIVO | OFENSIVO | DISCURSO_ODIO | SENSIVEL (o mais provável)
 *   $r['label_scores']  // ['NAO_OFENSIVO' => 0.1, 'OFENSIVO' => 0.7, ...] (somam 1)
 */
final class OffenseDetectorClient
{
    public function __construct(
        private string $baseUrl,
        private ?string $apiKey = null,
        private float $timeoutSeconds = 3.0,
        // Se a API estiver fora do ar: 'review' manda pra moderação (seguro), 'approved' deixa passar.
        private string $fallbackStatus = 'review',
    ) {
        $this->baseUrl = rtrim($baseUrl, '/');
    }

    /** Analisa um texto. Sempre retorna um array com 'status' (approved | review | blocked). */
    public function analyze(string $text, ?string $id = null, array $metadata = []): array
    {
        $payload = ['text' => $text, 'id' => $id];
        if ($metadata) {
            $payload['metadata'] = $metadata;
        }
        try {
            return $this->post('/v1/analyze', $payload);
        } catch (\Throwable $e) {
            return $this->fallback($id, $e);
        }
    }

    /**
     * Analisa até 100 textos de uma vez.
     * @param array<int, array{text: string, id?: string}> $items
     */
    public function analyzeBatch(array $items): array
    {
        try {
            return $this->post('/v1/analyze/batch', ['items' => array_values($items)])['results'];
        } catch (\Throwable $e) {
            return array_map(fn ($it) => $this->fallback($it['id'] ?? null, $e), $items);
        }
    }

    public function health(): bool
    {
        try {
            return ($this->request('GET', '/health')['status'] ?? null) === 'ok';
        } catch (\Throwable) {
            return false;
        }
    }

    private function post(string $path, array $payload): array
    {
        return $this->request('POST', $path, $payload);
    }

    private function request(string $method, string $path, ?array $payload = null): array
    {
        $ch = curl_init($this->baseUrl . $path);
        $headers = ['Accept: application/json'];
        if ($this->apiKey) {
            $headers[] = 'X-API-Key: ' . $this->apiKey;
        }
        $opts = [
            CURLOPT_RETURNTRANSFER => true,
            CURLOPT_CUSTOMREQUEST => $method,
            CURLOPT_TIMEOUT_MS => (int) ($this->timeoutSeconds * 1000),
            CURLOPT_CONNECTTIMEOUT_MS => 1000,
        ];
        if ($payload !== null) {
            $headers[] = 'Content-Type: application/json';
            $opts[CURLOPT_POSTFIELDS] = json_encode($payload, JSON_UNESCAPED_UNICODE | JSON_THROW_ON_ERROR);
        }
        $opts[CURLOPT_HTTPHEADER] = $headers;
        curl_setopt_array($ch, $opts);

        $body = curl_exec($ch);
        $code = curl_getinfo($ch, CURLINFO_HTTP_CODE);
        $err = curl_error($ch);
        curl_close($ch);

        if ($body === false) {
            throw new \RuntimeException("Detect Ofense API inacessível: {$err}");
        }
        $data = json_decode((string) $body, true, 512, JSON_THROW_ON_ERROR);
        if ($code >= 400) {
            $detail = is_array($data) ? json_encode($data['detail'] ?? $data, JSON_UNESCAPED_UNICODE) : (string) $body;
            throw new \RuntimeException("Detect Ofense API respondeu {$code}: {$detail}");
        }
        return $data;
    }

    private function fallback(?string $id, \Throwable $e): array
    {
        error_log('[OffenseDetector] ' . $e->getMessage());
        return [
            'id' => $id,
            'status' => $this->fallbackStatus,
            'label' => null,
            'label_scores' => [],
            'offensive_score' => null,
            'categories' => [],
            'reasons' => [['rule' => 'api_unavailable', 'score' => 0, 'threshold' => null, 'action' => $this->fallbackStatus]],
            'error' => $e->getMessage(),
        ];
    }
}
