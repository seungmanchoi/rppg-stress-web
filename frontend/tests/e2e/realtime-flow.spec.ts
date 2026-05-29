import { test, expect } from '@playwright/test';

test('home renders and navigates to realtime mode', async ({ page }) => {
  await page.goto('/');
  await expect(page.getByText('rPPG Stress Web')).toBeVisible();
  await page.getByRole('link', { name: /실시간 모드 시작/ }).click();
  await expect(page).toHaveURL(/\/realtime$/);
  await expect(page.getByText(/측정 진행/)).toBeVisible();
});
