<?php
/*
 * Exemplo de uso no Laravel (copie as partes para o seu projeto).
 *
 * .env do Laravel:
 *   DETECT_API_URL=http://127.0.0.1:8000
 *   DETECT_API_KEY=troque-esta-chave
 *
 * config/services.php:
 *   'detect_ofense' => [
 *       'url' => env('DETECT_API_URL', 'http://127.0.0.1:8000'),
 *       'key' => env('DETECT_API_KEY'),
 *   ],
 */

// app/Providers/AppServiceProvider.php -> register()
//
// $this->app->singleton(OffenseDetectorClient::class, fn () => new OffenseDetectorClient(
//     config('services.detect_ofense.url'),
//     config('services.detect_ofense.key'),
// ));

// Em um controller / service:
//
// public function store(Request $request, OffenseDetectorClient $detector)
// {
//     $texto = $request->validate(['texto' => 'required|string|max:5000'])['texto'];
//     $comentario = Comentario::create(['texto' => $texto, 'status' => 'pendente']);
//
//     $r = $detector->analyze($texto, (string) $comentario->id);
//
//     $comentario->update([
//         'status'          => $r['status'],            // approved | review | blocked
//         'score_ofensivo'  => $r['offensive_score'],
//         'rotulo'          => $r['label'],          // NAO_OFENSIVO / OFENSIVO / DISCURSO_ODIO / SENSIVEL
//         'motivos'         => json_encode($r['reasons'], JSON_UNESCAPED_UNICODE),
//     ]);
//
//     return match ($r['status']) {
//         'blocked' => response()->json(['message' => 'Comentário viola as regras da comunidade.'], 422),
//         'review'  => response()->json(['message' => 'Comentário enviado para moderação.'], 202),
//         default   => response()->json($comentario, 201),
//     };
// }
//
// Dica: em produção, chame o detector numa fila (Job) se o tempo de resposta importar.
