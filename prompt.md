자. 현재 할 부분은 ablation study야. 우선 우리가 내세우고 있는 논문의 key feature 은 midpoint representation 이 있어 controllability가 증가한단 점과, teeth score로 explicit teeth score modeling 이 가능하다는 점. 
이 장점에 기반해 ablation study를 하려고 하는데, 우선
1.실시간으로 40-point geometry를 변화시켰을 때, 그리고 teeth score을 변화시켰을 때, 변화하는 roi-only generation 결과에 대해 실험해 보려고 해. 
2. 단순 스크립트 반복 실행에서 끝나지 않고, 화면상에 컨트롤 포인트가 떠 있을 경우, 그 control point들을 mouth drag로 변화시켜 보고, 그에 따라 newly generated 된 mouth roi가 변하는 모습을 보고 싶어. 물론 teeth score input field도 존재해 변화하는 teeth score도 볼 수 있게 대응해야겠지?
3.내가 생각한 ui는, 우선 현재 파이프라인 자체가 reference frame+mouth representation을 조합해 새 Mouth 모양을 만드는 구조잖아? 그러니 우선 처음 실행했을 때, reference frame을 선택하도록 하고(이건 config 파일에 넣어서 수정 가능하도록 하고), gui가 표기되는데 이 gui는 아까 말했던, 40-point geometry를 변경하는 window야. 처음 geometry도 다른 프레임에서 가져와서 결국 inference 시키는 형태일 거니까, 어떤 frame을 initially inference 시킬건지도 지정하는 config 파일이 필요하겠지.
4.gui상에서 수정이 발생하는 즉시,re-inference를 실행해 결과를 띄우는 윈도우가 필요해. 그럼 modification window, result window총 두개가 필요하겠지?
5.현재 디렉토리에 data가 없는데, 이건 추후에 넣을 예정이야.

