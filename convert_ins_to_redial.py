import json
import os
import argparse

def convert_inspired_to_redial(in_path: str, out_path: str):
    data = json.load(open(in_path, 'r', encoding='utf8'))
    new_data = []

    for conv in data:
        # ─── ① movie_id 뽑기 ───
        # inspired 데이터에 영화 ID가 있다면 그 키로, 없으면 -1
        movie_id     = conv.get('movie_id', -1)

        # ─── ② user_profile ───
        # 프로필 정보가 있다면 그 키로, 없으면 빈 dict
        user_profile = conv.get('user_profile', {})

        # ─── ③ sessions 리스트 구성 ───
        sessions = []
        # 예시: conv['dialogue'] 가 [문장1, 문장2, …], conv['response'] 가 [응답1, 응답2, …] 라고 가정
        dialogue = conv.get('dialogue', [])
        responses = conv.get('response', [])

        # dialogue-response 쌍을 ReDial 포맷의 session으로 매핑
        for hist, resp in zip(dialogue, responses):
            sessions.append({
                "history":        [hist] if isinstance(hist, str) else hist,
                "recommendations": [],      # 추천 리스트가 없으면 빈 리스트
                "response":       resp
            })

        new_data.append({
            "movie_id":     movie_id,
            "user_profile": user_profile,
            "sessions":     sessions
        })

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf8') as f:
        json.dump(new_data, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input",  required=True,  help="원본 Inspired JSON 파일 경로")
    p.add_argument("--output", required=True,  help="변환된 ReDial JSON 파일 경로")
    args = p.parse_args()
    convert_inspired_to_redial(args.input, args.output)