import { Body, Controller, Get, HttpCode, HttpStatus, Param, Post, Put } from '@nestjs/common';
import { ApiTags } from '@nestjs/swagger';
import { mapAsset } from 'src/dtos/asset-response.dto.js';
import type { AuthDto } from 'src/dtos/auth.dto.js';
import type { SearchResponseDto } from 'src/dtos/search.dto.js';
import { AssetVisibility, Permission } from 'src/enum.js';
import { Auth, Authenticated } from 'src/middleware/auth.guard.js';
import {
  RaterAssetScoresDto,
  RaterMetadataSearchDto,
  RaterMetricsDto,
  RaterScoresDto,
  RaterScoresResponseDto,
  RaterSearchDto,
  RaterSearchResponseDto,
  RaterSmartSearchDto,
} from 'src/rater/rater.dto.js';
import { RaterRepository } from 'src/rater/rater.repository.js';
import { AccessRepository } from 'src/repositories/access.repository.js';
import { SearchRepository } from 'src/repositories/search.repository.js';
import { SearchService } from 'src/services/search.service.js';
import { requireAccess } from 'src/utils/access.js';
import { applyLockedVisibilityPolicy, collectFilterIds } from 'src/utils/search-filter.js';
import { UUIDParamDto } from 'src/validation.js';

@ApiTags('Takeout Rater')
@Controller('rater')
export class RaterController {
  constructor(
    private repository: RaterRepository,
    private accessRepository: AccessRepository,
    private searchRepository: SearchRepository,
    private searchService: SearchService,
  ) {}

  @Get('metrics')
  @Authenticated({ permission: Permission.AssetRead })
  async getMetrics(): Promise<RaterMetricsDto> {
    return { metrics: await this.repository.getMetrics() };
  }

  @Put('metrics')
  @Authenticated({ permission: Permission.AssetUpdate })
  @HttpCode(HttpStatus.NO_CONTENT)
  updateMetrics(@Body() dto: RaterMetricsDto): Promise<void> {
    return this.repository.upsertMetrics(dto.metrics);
  }

  @Put('scores')
  @Authenticated({ permission: Permission.AssetUpdate })
  async updateScores(@Auth() auth: AuthDto, @Body() dto: RaterScoresDto): Promise<RaterScoresResponseDto> {
    return { matched: await this.repository.upsertScores(auth.user.id, dto) };
  }

  @Get('assets/:id')
  @Authenticated({ permission: Permission.AssetRead })
  async getAssetScores(@Auth() auth: AuthDto, @Param() { id }: UUIDParamDto): Promise<RaterAssetScoresDto> {
    await requireAccess(this.accessRepository, { auth, permission: Permission.AssetRead, ids: [id] });
    return { scores: await this.repository.getAssetScores(id) };
  }

  @Post('search')
  @Authenticated({ permission: Permission.AssetRead })
  @HttpCode(HttpStatus.OK)
  async search(@Auth() auth: AuthDto, @Body() dto: RaterSearchDto): Promise<RaterSearchResponseDto> {
    const { scores, orderBy, size, offset } = dto;
    const filter = applyLockedVisibilityPolicy(auth, {
      visibility: { eq: AssetVisibility.Timeline },
      trashedAt: { eq: null },
      ...dto.filter,
    });
    const albumIds = collectFilterIds(filter, 'albumIds');
    if (albumIds.length > 0) {
      await requireAccess(this.accessRepository, { auth, permission: Permission.AlbumRead, ids: albumIds });
    }

    const options = { filter, scores, orderBy };
    const [rows, total] = await Promise.all([
      this.repository.search(auth.user.id, options, { size, offset }),
      offset === 0 ? this.repository.count(auth.user.id, options) : null,
    ]);
    return {
      items: rows.slice(0, size).map((asset) => mapAsset(asset, { auth })),
      nextOffset: rows.length > size ? offset + size : null,
      total,
    };
  }

  @Post('search/metadata')
  @Authenticated({ permission: Permission.AssetRead })
  @HttpCode(HttpStatus.OK)
  async searchMetadata(@Auth() auth: AuthDto, @Body() dto: RaterMetadataSearchDto): Promise<SearchResponseDto> {
    const service = await this.getSearchService(dto);
    return service.searchMetadata(auth, dto.terms);
  }

  @Post('search/smart')
  @Authenticated({ permission: Permission.AssetRead })
  @HttpCode(HttpStatus.OK)
  async searchSmart(@Auth() auth: AuthDto, @Body() dto: RaterSmartSearchDto): Promise<SearchResponseDto> {
    const service = await this.getSearchService(dto);
    return service.searchSmart(auth, dto.terms);
  }

  /** Immich's search service for one request, on a repository that also knows the scores. */
  private async getSearchService(options: Pick<RaterSearchDto, 'scores' | 'orderBy'>): Promise<SearchService> {
    const searchRepository = await this.repository.extendSearch(this.searchRepository, options);
    return Object.create(this.searchService, { searchRepository: { value: searchRepository } }) as SearchService;
  }
}
