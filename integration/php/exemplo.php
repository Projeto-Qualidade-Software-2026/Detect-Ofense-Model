<?php
// php integration/php/exemplo.php   (com a API rodando em outro terminal)

require __DIR__ . '/OffenseDetectorClient.php';

$client = new OffenseDetectorClient(
    baseUrl: getenv('DETECT_API_URL') ?: 'http://127.0.0.1:8000',
    apiKey: getenv('DETECT_API_KEY') ?: 'troque-esta-chave',
);

echo $client->health() ? "API ok\n" : "API fora do ar (vai usar o fallback)\n";

$comentarios = [
    ['id' => 'c1', 'text' => 'Que foto linda, parabéns!'],
    ['id' => 'c2', 'text' => 'Cala a boca, seu idiota'],
    ['id' => 'c3', 'text' => 'Vai tomar no cu, lixo'],
];

foreach ($client->analyzeBatch($comentarios) as $r) {
    $acao = match ($r['status']) {
        'approved' => 'publicar',
        'review'   => 'mandar para moderação',
        'blocked'  => 'bloquear',
    };
    printf("[%s] %-8s %-13s score=%s -> %s\n", $r['id'], $r['status'], $r['label'] ?? '-', $r['offensive_score'] ?? '-', $acao);
}
